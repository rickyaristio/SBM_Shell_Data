"""
Nonhomogeneous Dirichlet (x < 0.5) and Neumann (x >= 0.5) data on an immersed disk, exact solution of
Kiendl et al. (2015), Ex. 5.1 (see disk_annulus_setup.py). Usage: python3 run_disk_annulus.py <mls|taylor|gap> <t> [max_level]
Properties 1 (Dirichlet half): all components constrained; properties 2 (Neumann half): in-plane translations
and drilling constrained, w and the rotations free with the exact shear force and edge moment (FORCE, MOMENT).
"""
import json, math, os, sys
import KratosMultiphysics as KM
import KratosMultiphysics.StructuralMechanicsApplication as SMA
import KratosMultiphysics.LinearSolversApplication  # noqa: F401
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import StructuralMechanicsAnalysis
import disk_annulus_setup as nc

GAMMA = 10.0
FTYPE = {"mls": 0, "taylor": 1, "gap": 2}
MASK = {1: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 2: [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]}
if os.environ.get("NH_ALLD"):                       # diagnostic: Dirichlet on the whole rim
    MASK[2] = MASK[1]
_NM = os.environ.get("NH_NMASK")                     # diagnostic: Neumann side frees only w ("shear") or theta ("moment")
if _NM == "shear":
    MASK[2] = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
elif _NM == "moment":
    MASK[2] = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
elif _NM == "free":                                  # fully free half rim (P = 0), shear force and edge moment (2026-12-07)
    MASK[2] = [0.0] * 6


def parameters(mesh, materials):
    solver = {"time_stepping": {"time_step": 1.0}, "solver_type": "static_shifted_boundary",
              "model_part_name": "Structure", "domain_size": 3, "echo_level": 0, "analysis_type": "linear",
              "model_import_settings": {"input_type": "mdpa", "input_filename": mesh},
              "material_import_settings": {"materials_filename": materials}, "rotation_dofs": True,
              "volumetric_strain_dofs": False, "linear_solver_settings": {"solver_type": "pardiso_lu"},
              "conforming_basis": True, "extension_operator_type": "MLS", "mls_extension_operator_order": 1,
              "sbm_interface_condition_name": "DisplacementShellShiftedBoundaryCondition"}
    return KM.Parameters(json.dumps({
        "problem_data": {"problem_name": mesh, "parallel_type": "OpenMP", "echo_level": 0, "start_time": 0.0, "end_time": 0.99},
        "solver_settings": solver,
        "processes": {"constraints_process_list": [], "loads_process_list": [], "list_other_processes": []},
        "output_processes": {},
        "analysis_stage": "KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis"}))


def write_materials(path, t):
    props = []
    for pid, smp in ((1, "Parts_Dirichlet"), (2, "Parts_Neumann")):
        props.append({"model_part_name": f"Structure.{smp}", "properties_id": pid,
                      "Material": {"constitutive_law": {"name": "LinearElasticPlaneStress2DLaw"},
                                   "Variables": {"THICKNESS": t, "YOUNG_MODULUS": nc.E, "POISSON_RATIO": nc.NU,
                                                 "DENSITY": 1.0 / t, "PENALTY_COEFFICIENT": GAMMA,
                                                 "SHELL_SHEAR_FORMULATION": 0}, "Tables": {}}})
    json.dump({"properties": props}, open(path, "w"), indent=2)

def capture(mp, path):
    """NH_CAPTURE: save nodes, displacements, rotations and triangles (ACTIVE flags) for boundary_norms.py (2026-12-03)."""
    import numpy as np
    nodes = list(mp.Nodes); idx = {n.Id: i for i, n in enumerate(nodes)}
    np.savez(path, xyz=np.array([[n.X0, n.Y0, n.Z0] for n in nodes]),
             disp=np.array([list(n.GetSolutionStepValue(KM.DISPLACEMENT)) for n in nodes]),
             rot=np.array([list(n.GetSolutionStepValue(KM.ROTATION)) for n in nodes]),
             tris=np.array([[idx[g.Id] for g in e.GetGeometry()] for e in mp.Elements]),
             active=np.array([e.Is(KM.ACTIVE) if e.IsDefined(KM.ACTIVE) else True for e in mp.Elements]))


def assign_edges_atallah(mp):
    """Sideset of each interface element by Atallah et al. (2021), eq. (14): L = sidesets of the closest points x_a, x_b
    of the surrogate-edge end nodes; one sideset -> that one; two -> argmax_s sum_i n~ . n_s(x_i), with n_s(x_i) the rim
    normal at x_i if x_i lies on Gamma_s, otherwise at the point of Gamma_s closest to x_i (the nearer switch point).
    Surrogate edge = element edge shared with a non-ACTIVE element. Properties 1 = Dirichlet half, 2 = Neumann half."""
    edges = {}
    for e in mp.Elements:
        g = e.GetGeometry()
        for k in range(3):
            key = tuple(sorted((g[(k + 1) % 3].Id, g[(k + 2) % 3].Id)))
            edges.setdefault(key, []).append(e)
    def normal_on(side, xr, yr, nr):
        if (side == "D") == nc.is_dirichlet(xr, yr):
            return nr
        sy = 1.0 if yr > nc.YC else -1.0                             # nearer switch point (XC, YC +- R)
        return (0.0, sy)
    for e in mp.Elements:
        if not e.Is(KM.INTERFACE) or not e.Is(KM.ACTIVE):
            continue
        g = e.GetGeometry()
        f = {"D": 0.0, "N": 0.0}; sides = set()
        for k in range(3):
            a, b, c = g[(k + 1) % 3], g[(k + 2) % 3], g[k]
            others = [o for o in edges[tuple(sorted((a.Id, b.Id)))] if o.Id != e.Id]
            if not others or others[0].Is(KM.ACTIVE):
                continue                                                # not a surrogate edge
            tx, ty = b.X0 - a.X0, b.Y0 - a.Y0
            nx, ny = ty, -tx
            if nx * (c.X0 - a.X0) + ny * (c.Y0 - a.Y0) > 0.0:
                nx, ny = -nx, -ny                                       # outward from the element
            ln = math.hypot(nx, ny); nx, ny = nx / ln, ny / ln
            for p in (a, b):
                xr, yr, nr = nc.closest_on_rim(p.X0, p.Y0)
                sides.add("D" if nc.is_dirichlet(xr, yr) else "N")
                for side in ("D", "N"):
                    ns = normal_on(side, xr, yr, nr)
                    f[side] += nx * ns[0] + ny * ns[1]
        if not sides:
            continue
        side = next(iter(sides)) if len(sides) == 1 else max(f, key=f.get)
        e.Properties = mp.GetProperties(1 if side == "D" else 2)


def run_level(method, t, level, materials):
    mesh = os.path.join(nc.HERE, f"nh_sbm_{level}")

    class Stage(StructuralMechanicsAnalysis):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                r = math.hypot(node.X - nc.XC, node.Y - nc.YC)
                node.SetSolutionStepValue(KM.DISTANCE, 0, nc.level_set(node.X, node.Y))
                node.SetValue(KM.NORMAL, list(nc.closest_on_rim(node.X, node.Y)[2]) + [0.0] if r > 0.0 else [0.0, 0.0, 0.0])

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            for node in mp.Nodes:                                           # load p = f t^3 in +z
                node.SetSolutionStepValue(KM.VOLUME_ACCELERATION, 0, [0.0, 0.0, nc.fields(node.X0, node.Y0, t)[5]])
            for pid in (1, 2):
                pr = mp.GetProperties(pid)
                pr.SetValue(SMA.SBM_FORMULATION_TYPE, FTYPE[method])
                pr.SetValue(SMA.SBM_CONSTRAINED_DOFS, KM.Vector(MASK[pid]))
            # Data per surrogate node at its own mapped point (2026-12-04, Gauss-point edge rule): the element interpolates
            # them linearly to its quadrature points, as u_D(M_h(x~)) and t_N(M_h(x~)) in Collins et al. / Atallah et al.
            if not os.environ.get("NH_ELEMENT_DATA_ONLY"):
                for node in mp.Nodes:
                    if not nc.near_rim(node.X0, node.Y0):
                        continue                                        # interior nodes carry no surrogate edge
                    xr, yr, n = nc.closest_on_rim(node.X0, node.Y0)
                    u, th = nc.dirichlet_values(xr, yr, t)
                    node.SetValue(KM.DISPLACEMENT, u); node.SetValue(KM.ROTATION, th)
                    if not os.environ.get("NH_NOLOAD"):
                        f, m = nc.neumann_values(xr, yr, n, t)
                        sm, sq = float(os.environ.get("NH_MSIGN", 1.0)), float(os.environ.get("NH_QSIGN", 1.0))
                        node.SetValue(KM.FORCE, [sq * v for v in f]); node.SetValue(KM.MOMENT, [sm * v for v in m])
            if os.environ.get("NH_NODAL_DATA"):                             # Neumann data per node (mapped point)
                for node in mp.GetSubModelPart("Parts_Neumann").Nodes:
                    if not nc.near_rim(node.X0, node.Y0):
                        continue                                        # interior nodes carry no surrogate edge
                    xr, yr, n = nc.closest_on_rim(node.X0, node.Y0)
                    f, m = nc.neumann_values(xr, yr, n, t)
                    node.SetValue(KM.FORCE, f); node.SetValue(KM.MOMENT, m)
            if not os.environ.get("NH_CENTROID_RULE"):                      # Atallah et al. (2021), eq. (14)
                assign_edges_atallah(mp)
            for e in mp.Elements:                                           # data at the mapped surrogate-edge midpoint
                if not e.Is(KM.INTERFACE):
                    continue
                g = sorted(e.GetGeometry(), key=lambda n: n.GetSolutionStepValue(KM.DISTANCE))[:2]
                xr, yr, n = nc.closest_on_rim(0.5 * (g[0].X0 + g[1].X0), 0.5 * (g[0].Y0 + g[1].Y0))
                if e.Properties.Id == 1 or os.environ.get("NH_ALLD"):
                    u, th = nc.dirichlet_values(xr, yr, t)
                    e.SetValue(KM.DISPLACEMENT, u); e.SetValue(KM.ROTATION, th)
                else:
                    f, m = nc.neumann_values(xr, yr, n, t)
                    sm, sq = float(os.environ.get("NH_MSIGN", 1.0)), float(os.environ.get("NH_QSIGN", 1.0))   # diagnostics
                    f, m = [sq * v for v in f], [sm * v for v in m]
                    if _NM:                                   # constrained components keep their exact values
                        u, th = nc.dirichlet_values(xr, yr, t)
                        e.SetValue(KM.DISPLACEMENT, u); e.SetValue(KM.ROTATION, th)
                    if not os.environ.get("NH_NOLOAD"):         # diagnostic: homogeneous Neumann
                        e.SetValue(KM.FORCE, f); e.SetValue(KM.MOMENT, m)
        def InitializeSolutionStep(self):
            super().InitializeSolutionStep()                              # conditions exist only from here on
            mp = self._GetSolver().GetComputingModelPart()
            if os.environ.get("NH_DIAG_COND") and mp.HasSubModelPart("shifted_boundary"):
                ids = {}
                for c in mp.GetSubModelPart("shifted_boundary").Conditions:
                    p = c.GetGeometry().Center(); key = (c.Properties.Id, "D" if p.X < nc.XC else "N")
                    ids[key] = ids.get(key, 0) + 1
                print("    shifted_boundary conditions (properties id, half):", ids, flush=True)
            if mp.HasSubModelPart("shifted_boundary"):                      # MLS conditions on Gamma_D
                for c in mp.GetSubModelPart("shifted_boundary").Conditions:
                    # data at the condition's quadrature point on the true boundary (its geometry is the MLS cloud,
                    # whose centre lies O(h) along the rim from it; fixed 2026-12-03)
                    p = c.GetValue(KM.INTEGRATION_COORDINATES) if c.Has(KM.INTEGRATION_COORDINATES) else c.GetGeometry().Center()
                    xr, yr, n = nc.closest_on_rim(p[0], p[1])
                    u, th = nc.dirichlet_values(xr, yr, t) if (nc.is_dirichlet(xr, yr) or os.environ.get("NH_ALLD") or _NM) else ([0.0] * 3, [0.0] * 3)
                    if os.environ.get("NH_CONDZERO"):                  # diagnostic: homogeneous condition data
                        u, th = [0.0] * 3, [0.0] * 3
                    c.SetValue(KM.DISPLACEMENT, u); c.SetValue(KM.ROTATION, th)
                    # Zorrilla et al. (2024): Gamma_D / Gamma_N by the point's location on Gamma, Neumann data at the point
                    neu = not (nc.is_dirichlet(xr, yr) or os.environ.get("NH_ALLD"))
                    c.Properties = mp.GetProperties(2 if neu else 1)
                    if neu and not os.environ.get("NH_NOLOAD"):
                        f, m = nc.neumann_values(xr, yr, n, t)
                        c.SetValue(KM.FORCE, f); c.SetValue(KM.MOMENT, m)


    sim = Stage(KM.Model(), parameters(mesh, materials))
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    c = min(mp.Nodes, key=lambda n: math.hypot(n.X0 - nc.XC, n.Y0 - nc.YC))
    print(f"    centre ({c.X0:.3f},{c.Y0:.3f}): u_z={c.GetSolutionStepValue(KM.DISPLACEMENT_Z):.6e} exact={nc.fields(c.X0, c.Y0, t)[0]:.6e}; "
          f"rot=({c.GetSolutionStepValue(KM.ROTATION_X):.3e},{c.GetSolutionStepValue(KM.ROTATION_Y):.3e}) exact=({-nc.fields(c.X0, c.Y0, t)[2]:.3e},{nc.fields(c.X0, c.Y0, t)[1]:.3e})", flush=True)
    if os.environ.get("NH_CAPTURE"):
        capture(mp, os.path.join(nc.HERE, "results", f"field_{method}_t{t:g}{os.environ.get('NH_TAG', '')}_l{level}.npz"))
    return nc.l2_error_w(mp, t)


def install_gap_jumps():
    """SBM_GAP_JUMP=1: Collins' jump-term conditions (as in 5_2_1_circular_plate/run_circular_plate.py)."""
    original = StructuralMechanicsAnalysis.InitializeSolutionStep

    def initialize_solution_step(self):
        mp = self._GetSolver().GetComputingModelPart()
        if not mp.HasSubModelPart("GapJumps"):
            SMA.CreateSbmGapJumpConditions(mp, mp.CreateSubModelPart("GapJumps"))
        original(self)

    StructuralMechanicsAnalysis.InitializeSolutionStep = initialize_solution_step


def main():
    method, t = sys.argv[1], float(sys.argv[2])
    if os.environ.get("SBM_GAP_JUMP"):
        install_gap_jumps()
    levels = range(int(sys.argv[3]) + 1) if len(sys.argv) > 3 else nc.LEVELS
    os.makedirs(os.path.join(nc.HERE, "results"), exist_ok=True)
    materials = os.path.join(nc.HERE, "results", f"materials_{method}_t{t:g}_{os.getpid()}.json")
    write_materials(materials, t)
    hs, errs, rels = [], [], []
    for lvl in levels:
        err, rel = run_level(method, t, lvl, materials)
        h = (nc.BOX[1] - nc.BOX[0]) / (8 * 2 ** lvl)
        hs.append(h); errs.append(err); rels.append(rel)
        print(f"[{method} t={t:g}] level {lvl} h={h:.5f} L2={err:.4e} rel={rel:.3e}", flush=True)
    rates = [math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(errs) - 1)]
    print(f"[{method} t={t:g}] rates = {[round(r, 3) for r in rates]}", flush=True)
    json.dump({"method": method, "t": t, "h": hs, "errs": errs, "rel": rels, "rates": rates},
              open(os.path.join(nc.HERE, "results", f"nh_{method}_t{t:g}{os.environ.get('NH_TAG', '')}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
