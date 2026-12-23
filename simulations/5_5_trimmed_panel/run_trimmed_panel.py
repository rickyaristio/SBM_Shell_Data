"""
Trimmed cylindrical panel. Usage: python3 run_trimmed_panel.py <bodyfitted|mls|taylor|gap> <clamped|ss0|clampfree> <level[:level]> [--ref]
  --ref (bodyfitted only): save the solution of the given level as results/ref_<bc>.npz.
  SHOWCASE_SHIFT="ds,dy": rigid shift of the trimming curves. The self-weight is rotated with the shift about the cylinder
  axis, so that the problem is a rigid motion of the unshifted one and the same reference applies (error measured in n_0).
  SHOWCASE_KAPPA=1: also compute the condition number (5_4_conditioning_penalty/condition_number_hook.py).
  gamma = 10, DSG, self-weight q = 1, Gap-SBM with SBM_NODAL_SHIFT=1 (set by the launcher).
"""
import json
import math
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

import KratosMultiphysics as KM
import KratosMultiphysics.StructuralMechanicsApplication as SMA
import KratosMultiphysics.LinearSolversApplication  # noqa: F401
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import StructuralMechanicsAnalysis

import trimmed_panel_setup as sc

GAMMA = 10.0
SNAP = 1.0e-4               # level-set tolerance, in units of h
FTYPE = {"mls": 0, "taylor": 1, "gap": 2}
MASK = {"clamped": [1.0] * 6, "ss0": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]}
# "clampfree" (2026-12-07): outer contour clamped (properties 1), the four cutouts free with zero tractions (properties 2, P = 0)
FREE_MASK = [0.0] * 6
_GP = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]
SHIFT = tuple(float(v) for v in os.environ.get("SHOWCASE_SHIFT", "0,0").split(","))
A0 = SHIFT[0] / sc.R_CYL
N0 = np.array([math.sin(A0), 0.0, math.cos(A0)])          # direction of the self-weight (opposite) and of the measured deflection


def parameters(method, mesh, materials):
    sbm = method in FTYPE
    solver = {"time_stepping": {"time_step": 1.0}, "solver_type": "static_shifted_boundary" if sbm else "static",
              "model_part_name": "Structure", "domain_size": 3, "echo_level": 0, "analysis_type": "linear",
              "model_import_settings": {"input_type": "mdpa", "input_filename": mesh},
              "material_import_settings": {"materials_filename": materials},
              "rotation_dofs": True, "volumetric_strain_dofs": False,
              "linear_solver_settings": {"solver_type": "pardiso_lu"}}
    if sbm:
        solver.update({"conforming_basis": True, "extension_operator_type": "MLS", "mls_extension_operator_order": 1,
                       "sbm_interface_condition_name": "DisplacementShellShiftedBoundaryCondition"})
    return KM.Parameters(json.dumps({
        "problem_data": {"problem_name": os.path.basename(mesh), "parallel_type": "OpenMP", "echo_level": 0,
                         "start_time": 0.0, "end_time": 0.99},
        "solver_settings": solver,
        "processes": {"constraints_process_list": [], "loads_process_list": [{
            "python_module": "assign_vector_by_direction_process", "kratos_module": "KratosMultiphysics",
            "process_name": "AssignVectorByDirectionProcess",
            "Parameters": {"model_part_name": "Structure.Parts_Solid_Structure", "variable_name": "VOLUME_ACCELERATION",
                           "constrained": False, "modulus": 1.0, "direction": list(-N0),
                           "interval": [0.0, "End"]}}], "list_other_processes": []},
        "output_processes": {},
        "analysis_stage": "KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis"}))


def write_materials(path):
    with open(path, "w") as f:
        json.dump({"properties": [{"model_part_name": "Structure.Parts_Solid_Structure", "properties_id": 1,
                                   "Material": {"constitutive_law": {"name": "LinearElasticPlaneStress2DLaw"},
                                                "Variables": {"THICKNESS": sc.T, "YOUNG_MODULUS": sc.E, "POISSON_RATIO": sc.NU,
                                                              "DENSITY": sc.Q / sc.T, "PENALTY_COEFFICIENT": GAMMA,
                                                              "SHELL_SHEAR_FORMULATION": int(os.environ.get("SHOWCASE_SHEAR", "0"))}, "Tables": {}}}]}, f)


def solve(method, bc, level, materials):
    sbm = method in FTYPE
    mesh = os.path.join(sc.HERE, "meshes", f"{'sbm' if sbm else 'fitted'}_{level}")

    class Stage(StructuralMechanicsAnalysis):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            if sbm:
                for node in self._GetSolver().GetComputingModelPart().Nodes:
                    s, y = sc.to_param(node.X, node.Y, node.Z)
                    d, g = sc.phi(s, y, SHIFT)
                    if abs(d) < SNAP * sc.cc.A_BOX / (4 * 2 ** level):          # node (almost) on a trimming curve: degenerate MLS stencil
                        d = math.copysign(SNAP * sc.cc.A_BOX / (4 * 2 ** level), d)
                    node.SetSolutionStepValue(KM.DISTANCE, 0, d)
                    node.SetValue(KM.NORMAL, list(sc.tangent(s, g[0], g[1])))

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            if sbm:
                for cond in mp.GetSubModelPart("shifted_boundary").Conditions:
                    cond.SetValue(KM.DISPLACEMENT, [0.0, 0.0, 0.0])
                mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, FTYPE[method])
                mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KM.Vector(MASK["clamped" if bc == "clampfree" else bc]))
                if bc == "clampfree":
                    p2 = free_properties(mp)
                    for e in mp.Elements:
                        if e.Is(KM.INTERFACE) and e.Is(KM.ACTIVE):
                            c = e.GetGeometry().Center()
                            if sc.closest_curve(*sc.to_param(c.X, c.Y, c.Z), SHIFT) > 0:
                                e.Properties = p2
            else:
                fixed = [KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z]
                if bc in ("clamped", "clampfree"):
                    fixed += [KM.ROTATION_X, KM.ROTATION_Y, KM.ROTATION_Z]
                for node in mp.GetSubModelPart("Rim").Nodes:
                    if bc == "clampfree" and sc.closest_curve(*sc.to_param(node.X0, node.Y0, node.Z0)) > 0:
                        continue                                    # cutout: free
                    for var in fixed:
                        node.Fix(var)
                        node.SetSolutionStepValue(var, 0, 0.0)

        def InitializeSolutionStep(self):
            super().InitializeSolutionStep()
            mp = self._GetSolver().GetComputingModelPart()
            if sbm and bc == "clampfree" and mp.HasSubModelPart("shifted_boundary"):     # MLS conditions: by their point on Gamma
                p2 = free_properties(mp)
                for c in mp.GetSubModelPart("shifted_boundary").Conditions:
                    if not c.Has(KM.INTEGRATION_COORDINATES):
                        continue
                    q = c.GetValue(KM.INTEGRATION_COORDINATES)
                    if sc.closest_curve(*sc.to_param(q[0], q[1], q[2]), SHIFT) > 0:
                        c.Properties = p2

    sim = Stage(KM.Model(), parameters(method, mesh, materials))
    sim.Run()
    return sim._GetSolver().GetComputingModelPart()


def free_properties(mp):
    """Properties 2: copy of properties 1 with all components free (created once)."""
    p1 = mp.GetProperties(1)
    if not mp.HasProperties(2):
        p2 = mp.GetProperties(2)
        for var in (KM.THICKNESS, KM.YOUNG_MODULUS, KM.POISSON_RATIO, KM.DENSITY, KM.CONSTITUTIVE_LAW):
            p2.SetValue(var, p1.GetValue(var))
        p2.SetValue(KM.PENALTY_COEFFICIENT, p1.GetValue(KM.PENALTY_COEFFICIENT))
        p2.SetValue(SMA.SHELL_SHEAR_FORMULATION, p1.GetValue(SMA.SHELL_SHEAR_FORMULATION))
        p2.SetValue(SMA.SBM_FORMULATION_TYPE, p1.GetValue(SMA.SBM_FORMULATION_TYPE))
        p2.SetValue(SMA.SBM_CONSTRAINED_DOFS, KM.Vector(FREE_MASK))
    return mp.GetProperties(2)


def l2_error(mp, active_only, ref):
    tot = 0.0
    for e in mp.Elements:
        if active_only and not e.Is(KM.ACTIVE):
            continue
        g = e.GetGeometry()
        p = [np.array([n.X0, n.Y0, n.Z0]) for n in g]
        area = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        un = [float(N0 @ np.array(list(n.GetSolutionStepValue(KM.DISPLACEMENT)))) for n in g]
        for (a, b, c) in _GP:
            q = a * p[0] + b * p[1] + c * p[2]
            s, y = sc.to_param(*q)
            u_ref = float(ref(s - SHIFT[0], y - SHIFT[1]))
            if not math.isnan(u_ref):
                tot += area / 3.0 * (a * un[0] + b * un[1] + c * un[2] - u_ref) ** 2
    return math.sqrt(tot)


def install_gap_jumps():
    """SBM_GAP_JUMP=1: Collins' jump-term conditions (as in 5_2_4_disk_annulus/run_disk_annulus.py), 2026-12-07 diagnostic."""
    original = StructuralMechanicsAnalysis.InitializeSolutionStep

    def initialize_solution_step(self):
        mp = self._GetSolver().GetComputingModelPart()
        if not mp.HasSubModelPart("GapJumps"):
            SMA.CreateSbmGapJumpConditions(mp, mp.CreateSubModelPart("GapJumps"))
        original(self)

    StructuralMechanicsAnalysis.InitializeSolutionStep = initialize_solution_step


def main():
    method, bc, arg = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.environ.get("SBM_GAP_JUMP"):
        install_gap_jumps()
    tag = os.environ.get("SHOWCASE_TAG", "")
    levels = range(int(arg.split(":")[0]), int(arg.split(":")[1]) + 1) if ":" in arg else [int(arg)]
    materials = os.path.join(sc.HERE, "results", f"materials_{method}_{bc}{tag}_{os.getpid()}.json")
    write_materials(materials)
    if os.environ.get("SHOWCASE_KAPPA"):
        sys.path.insert(0, os.path.join(os.path.dirname(sc.HERE), "5_4_conditioning_penalty"))
        import condition_number_hook as kc
        kc.install()
    if "--ref" in sys.argv:
        mp = solve(method, bc, levels[0], materials)
        # nodes of the computed domain only (for an SBM solution as reference, 2026-12-03: inactive nodes carry zeros)
        ids = {g.Id for e in mp.Elements if (method not in FTYPE or e.Is(KM.ACTIVE)) for g in e.GetGeometry()}
        nodes = [n for n in mp.Nodes if n.Id in ids]
        pts = [sc.to_param(n.X0, n.Y0, n.Z0) for n in nodes]
        np.savez(os.path.join(sc.HERE, "results", f"ref_{bc}{os.environ.get('SHOWCASE_REFTAG', '')}.npz"), s=[p[0] for p in pts], y=[p[1] for p in pts],
                 uz=[n.GetSolutionStepValue(KM.DISPLACEMENT_Z) for n in nodes])
        print(f"[{method} {bc}] reference level {levels[0]} written, max|u_z|={max(abs(n.GetSolutionStepValue(KM.DISPLACEMENT_Z)) for n in mp.Nodes):.4e}", flush=True)
        os.remove(materials)
        return
    rd = np.load(os.path.join(sc.HERE, "results", f"ref_{bc}{os.environ.get('SHOWCASE_REFTAG', '')}.npz"))
    ref = LinearNDInterpolator(np.column_stack([rd["s"], rd["y"]]), rd["uz"])
    out = []
    for lvl in levels:
        mp = solve(method, bc, lvl, materials)
        err = l2_error(mp, method in FTYPE, ref)
        h = 2.0 * sc.cc.A_BOX / (8 * 2 ** lvl) if method in FTYPE else 0.25 / 2 ** lvl
        rec = {"level": lvl, "h": h, "err": err}
        if os.environ.get("SHOWCASE_KAPPA"):
            rec.update(kc.RECORDS[-1])
        out.append(rec)
        print(f"[{method} {bc}{tag}] level {lvl} h={h:.5f} L2={err:.4e} {rec.get('kappa_scaled', '')}", flush=True)
    errs, hs = [r["err"] for r in out], [r["h"] for r in out]
    rates = [math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(errs) - 1)]
    print(f"[{method} {bc}{tag}] rates = {[round(r, 3) for r in rates]}", flush=True)
    with open(os.path.join(sc.HERE, "results", f"run_{method}_{bc}{tag}.json"), "w") as f:
        json.dump({"method": method, "bc": bc, "shift": SHIFT, "levels": out, "rates": rates}, f, indent=2)
    os.remove(materials)


if __name__ == "__main__":
    main()
