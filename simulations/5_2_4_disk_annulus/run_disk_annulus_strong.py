"""
Body-fitted (Strong conforming) reference for the nonhomogeneous-data test (disk_annulus_setup.py): disk mesh of
5_2_1_circular_plate scaled to R = 0.35 at (0.5, 0.5). Rim x < 0.5: exact w and rotations fixed strongly.
Rim x >= 0.5: u, v, drilling fixed (0); case "shear": w free with the exact shear force, rotations fixed exactly;
case "moment": w fixed exactly, rotations free with the exact edge moment; case "full": w and rotations free.
Neumann data as consistent nodal loads (2-point Gauss on each rim edge). Usage: run_disk_annulus_strong.py <case> <t> [max_level]
"""
import json, math, os, sys
import numpy as np
import KratosMultiphysics as KM
import KratosMultiphysics.StructuralMechanicsApplication as SMA
import KratosMultiphysics.LinearSolversApplication  # noqa: F401
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import StructuralMechanicsAnalysis
import disk_annulus_setup as nc
sys.path.insert(0, os.path.join(nc.HERE, "..", "5_2_1_circular_plate"))
import circular_plate_setup as cc


def annulus_mesh(level):
    """Structured polar mesh of the annulus RI < r < R (2026-12-07): 24 * 2^l sectors, 2 * 2^l rings, each cell split
    along alternating diagonals. Returns nodes, triangles, h (outer chord), loops [outer, inner] (closed, ordered)."""
    nt, nr = 24 * 2 ** level, 2 * 2 ** level
    nodes = []
    for j in range(nr + 1):
        r = nc.RI + (nc.R - nc.RI) * j / nr
        for i in range(nt):
            a = 2.0 * math.pi * i / nt
            nodes.append((nc.XC + r * math.cos(a), nc.YC + r * math.sin(a)))
    nid = lambda i, j: j * nt + i % nt
    tris = []
    for j in range(nr):
        for i in range(nt):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return nodes, tris, 2.0 * math.pi * nc.R / nt, [[nid(i, nr) for i in range(nt)], [nid(i, 0) for i in range(nt)]]


def write_mesh(path, level):
    if nc.GEOM == "annulus":
        nodes, tris, h, loops = annulus_mesh(level)
        rim = loops[0] + loops[1]
        nrim = loops[1]
    else:
        nodes, tris, h, rim = cc.disk_mesh(level)
        s = nc.R / cc.R
        nodes = [(nc.XC + s * x, nc.YC + s * y) for (x, y) in nodes]
        nrim = [k for k in rim if nodes[k][0] >= nc.XC - 1e-12]
        loops = [rim]
    L = ["Begin ModelPartData", "End ModelPartData", "", "Begin Properties 0", "End Properties", "",
         "Begin Properties 1", "End Properties", "", "Begin Nodes"]
    L += [f"{i + 1:8d} {p[0]:.14f} {p[1]:.14f} 0.0" for i, p in enumerate(nodes)]
    L += ["End Nodes", "", "Begin Elements ShellThickElementCorotational3D3N"]
    L += [f"{e + 1:8d} 1 {a + 1} {b + 1} {c + 1}" for e, (a, b, c) in enumerate(tris)]
    L += ["End Elements", "", "Begin Conditions PointLoadCondition3D1N"]
    L += [f"{i + 1:8d} 1 {k + 1}" for i, k in enumerate(nrim)]
    L += ["End Conditions", "", "Begin Conditions PointMomentCondition3D1N"]
    L += [f"{len(nrim) + i + 1:8d} 1 {k + 1}" for i, k in enumerate(nrim)]
    L += ["End Conditions", "", "Begin SubModelPart Parts_Solid_Structure", "    Begin SubModelPartNodes"]
    L += [f"{i + 1:8d}" for i in range(len(nodes))]
    L += ["    End SubModelPartNodes", "    Begin SubModelPartElements"]
    L += [f"{e + 1:8d}" for e in range(len(tris))]
    L += ["    End SubModelPartElements", "    Begin SubModelPartConditions"]
    L += [f"{i + 1:8d}" for i in range(2 * len(nrim))]
    L += ["    End SubModelPartConditions", "End SubModelPart", "",
          "Begin SubModelPart Rim", "    Begin SubModelPartNodes"]
    L += [f"{k + 1:8d}" for k in rim]
    L += ["    End SubModelPartNodes", "End SubModelPart", ""]
    open(path + ".mdpa", "w").write("\n".join(L))
    return nodes, loops, h


def nodal_loads(nodes, loops, t):
    """Consistent nodal shear force and moment from the exact line data on the Neumann rim edges."""
    F, Mo = {}, {}
    g = [0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)]
    for a, b in (e for rim in loops for e in zip(rim, rim[1:] + rim[:1])):
        pa, pb = np.array(nodes[a]), np.array(nodes[b])
        le = np.linalg.norm(pb - pa)
        for s in g:
            p = (1 - s) * pa + s * pb
            if nc.is_dirichlet(p[0], p[1]):
                continue
            n = np.array(nc.closest_on_rim(p[0], p[1])[2])
            if os.environ.get("NH_FITTED_EDGE_NORMAL"):        # diagnostic 2026-12-07: normal of the polygonal rim edge
                n = np.array([pb[1] - pa[1], -(pb[0] - pa[0])]) / le
                if np.dot(n, p - np.array([nc.XC, nc.YC])) < 0.0:
                    n = -n
            f, m = nc.neumann_values(p[0], p[1], n, t)
            for k, wgt in ((a, 1 - s), (b, s)):
                F[k] = F.get(k, np.zeros(3)) + 0.5 * le * wgt * np.array(f)
                Mo[k] = Mo.get(k, np.zeros(3)) + 0.5 * le * wgt * np.array(m)
    return F, Mo

def capture(mp, path):
    """NH_CAPTURE: save nodes, displacements, rotations and triangles (ACTIVE flags) for boundary_norms.py (2026-12-03)."""
    import numpy as np
    nodes = list(mp.Nodes); idx = {n.Id: i for i, n in enumerate(nodes)}
    np.savez(path, xyz=np.array([[n.X0, n.Y0, n.Z0] for n in nodes]),
             disp=np.array([list(n.GetSolutionStepValue(KM.DISPLACEMENT)) for n in nodes]),
             rot=np.array([list(n.GetSolutionStepValue(KM.ROTATION)) for n in nodes]),
             tris=np.array([[idx[g.Id] for g in e.GetGeometry()] for e in mp.Elements]),
             active=np.array([e.Is(KM.ACTIVE) if e.IsDefined(KM.ACTIVE) else True for e in mp.Elements]))


def run_level(case, t, level, materials):
    mesh = os.path.join(nc.HERE, "results", f"nh_fitted_{case}_{level}")
    nodes, loops, h = write_mesh(mesh, level)
    F, Mo = nodal_loads(nodes, loops, t)
    params = KM.Parameters(json.dumps({
        "problem_data": {"problem_name": mesh, "parallel_type": "OpenMP", "echo_level": 0, "start_time": 0.0, "end_time": 0.99},
        "solver_settings": {"time_stepping": {"time_step": 1.0}, "solver_type": "static", "model_part_name": "Structure",
                            "domain_size": 3, "echo_level": 0, "analysis_type": "non_linear", "max_iteration": 20,
                            "convergence_criterion": "residual_criterion", "residual_relative_tolerance": 1e-12, "residual_absolute_tolerance": 1e-14,
                            "model_import_settings": {"input_type": "mdpa", "input_filename": mesh},
                            "material_import_settings": {"materials_filename": materials}, "rotation_dofs": True,
                            "volumetric_strain_dofs": False, "linear_solver_settings": {"solver_type": "pardiso_lu"}},
        "processes": {"constraints_process_list": [], "loads_process_list": [], "list_other_processes": []},
        "output_processes": {},
        "analysis_stage": "KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis"}))

    class Stage(StructuralMechanicsAnalysis):
        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            for node in mp.Nodes:
                node.SetSolutionStepValue(KM.VOLUME_ACCELERATION, 0, [0.0, 0.0, nc.fields(node.X0, node.Y0, t)[5]])
            for node in mp.GetSubModelPart("Rim").Nodes:
                u, th = nc.dirichlet_values(node.X0, node.Y0, t)
                neu = (not nc.is_dirichlet(node.X0, node.Y0) if nc.GEOM == "annulus" else node.X0 >= nc.XC - 1e-12) and case != "dirichlet"
                fix = [] if (neu and case == "free") else [(KM.DISPLACEMENT_X, 0.0), (KM.DISPLACEMENT_Y, 0.0), (KM.ROTATION_Z, 0.0)]
                if not neu or case == "moment":
                    fix.append((KM.DISPLACEMENT_Z, u[2]))
                if not neu or case == "shear":
                    fix += [(KM.ROTATION_X, th[0]), (KM.ROTATION_Y, th[1])]
                for var, val in fix:
                    node.Fix(var); node.SetSolutionStepValue(var, 0, val)
            n_load = len([1 for c in mp.Conditions]) // 2
            for i, c in enumerate(sorted(mp.Conditions, key=lambda c: c.Id)):
                k = c.GetGeometry()[0].Id - 1
                if i < n_load:
                    c.SetValue(SMA.POINT_LOAD, list(F.get(k, np.zeros(3))) if case in ("shear", "full", "free") else [0.0] * 3)
                else:
                    c.SetValue(SMA.POINT_MOMENT, list(Mo.get(k, np.zeros(3))) if case in ("moment", "full", "free") else [0.0] * 3)

    sim = Stage(KM.Model(), params)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    for e in mp.Elements:
        e.Set(KM.ACTIVE, True)
    if os.environ.get("NH_CAPTURE"):
        capture(mp, os.path.join(nc.HERE, "results", f"field_fitted_{case}_t{t:g}{os.environ.get('NH_TAG', '')}_l{level}.npz"))
    return nc.l2_error_w(mp, t), (h if nc.GEOM == "annulus" else h * nc.R / cc.R)


def main():
    case, t = sys.argv[1], float(sys.argv[2])
    levels = range(int(sys.argv[3]) + 1) if len(sys.argv) > 3 else range(5)
    os.makedirs(os.path.join(nc.HERE, "results"), exist_ok=True)
    materials = os.path.join(nc.HERE, "results", f"materials_fitted_{case}_{os.getpid()}.json")
    json.dump({"properties": [{"model_part_name": "Structure.Parts_Solid_Structure", "properties_id": 1,
               "Material": {"constitutive_law": {"name": "LinearElasticPlaneStress2DLaw"},
                            "Variables": {"THICKNESS": t, "YOUNG_MODULUS": nc.E, "POISSON_RATIO": nc.NU,
                                          "DENSITY": 1.0 / t, "SHELL_SHEAR_FORMULATION": 0}, "Tables": {}}}]},
              open(materials, "w"))
    hs, errs = [], []
    for lvl in levels:
        (err, rel), h = run_level(case, t, lvl, materials)
        hs.append(h); errs.append(err)
        print(f"[fitted {case} t={t:g}] level {lvl} h={h:.5f} L2={err:.4e} rel={rel:.3e}", flush=True)
    rates = [math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(errs) - 1)]
    print(f"[fitted {case} t={t:g}] rates = {[round(r, 3) for r in rates]}", flush=True)
    json.dump({"case": case, "t": t, "h": hs, "errs": errs, "rates": rates},
              open(os.path.join(nc.HERE, "results", f"nh_fitted_{case}_t{t:g}{os.environ.get('NH_TAG', '')}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
