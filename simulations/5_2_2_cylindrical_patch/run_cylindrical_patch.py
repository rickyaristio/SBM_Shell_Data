"""
Verification test B: curved patch on a cylinder with an arbitrarily cut rim (see cylindrical_patch_setup.py).

Usage: python3 run_cylindrical_patch.py <bodyfitted|mls|taylor|gap> <clamped|ss0> [max_level | a:b]
  - SBM variants: gamma = 10, DSG shear, DISTANCE = RHO - r(s, y), nodal NORMAL = outward closest-point tangent
    (Gap-SBM with SBM_NODAL_SHIFT=1 set by the launcher). Masks: clamped all six components, ss0 translations only.
  - bodyfitted (Strong conforming): disk mesh mapped onto the cylinder, rim fixed strongly.
  - Self-weight q = 1 (VOLUME_ACCELERATION, DENSITY = q / t).
  - L2 error of u_z over the computed elements, against Strong conforming at level REF_LEVEL
    (results/ref_<bc>.npz, written by running bodyfitted with level REF_LEVEL), interpolated in (s, y).
"""
import json
import math
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

import KratosMultiphysics as KM
import KratosMultiphysics.StructuralMechanicsApplication as SMA
import KratosMultiphysics.LinearSolversApplication  # noqa: F401  (pardiso_lu)
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import StructuralMechanicsAnalysis

import cylindrical_patch_setup as pc

GAMMA = float(os.environ.get("PATCH_GAMMA", 10.0))   # 2026-12-09: thin-study penalty sensitivity
FTYPE = {"mls": 0, "taylor": 1, "gap": 2}
MASK = {"clamped": [1.0] * 6, "ss0": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "hss": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]}   # hss: hard simple support, mask in the boundary frame (n, s, e3)
# 2026-12-10: selector frame, 1 = boundary frame (always for hss; PATCH_FRAME=1 for the equivalence checks)
def frame_of(bc):
    return 1 if bc == "hss" else int(os.environ.get("PATCH_FRAME", 0))
_GP = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]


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
                           "constrained": False, "modulus": 1.0, "direction": [0.0, 0.0, -1.0],
                           "interval": [0.0, "End"]}}], "list_other_processes": []},
        "output_processes": {},
        "analysis_stage": "KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis"}))


def write_materials(path):
    with open(path, "w") as f:
        json.dump({"properties": [{"model_part_name": "Structure.Parts_Solid_Structure", "properties_id": 1,
                                   "Material": {"constitutive_law": {"name": "LinearElasticPlaneStress2DLaw"},
                                                "Variables": {"THICKNESS": pc.T, "YOUNG_MODULUS": pc.E,
                                                              "POISSON_RATIO": pc.NU, "DENSITY": pc.Q / pc.T,
                                                              "PENALTY_COEFFICIENT": GAMMA,
                                                              "SHELL_SHEAR_FORMULATION": 0}, "Tables": {}}}]}, f)


def solve(method, bc, level, materials):
    sbm = method in FTYPE
    mesh = os.path.join(pc.HERE, f"patch_{'sbm' if sbm else 'fitted'}_{level}{pc.MESHTAG}")

    class Stage(StructuralMechanicsAnalysis):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            if sbm:
                for node in self._GetSolver().GetComputingModelPart().Nodes:
                    s, y = pc.to_param(node.X, node.Y, node.Z)
                    node.SetSolutionStepValue(KM.DISTANCE, 0, pc.RHO - math.hypot(s, y))
                    node.SetValue(KM.NORMAL, list(pc.tangent_outward(s, y)))

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            if sbm:
                for cond in mp.GetSubModelPart("shifted_boundary").Conditions:
                    cond.SetValue(KM.DISPLACEMENT, [0.0, 0.0, 0.0])
                mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, FTYPE[method])
                mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KM.Vector(MASK[bc]))
                mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_FRAME, frame_of(bc))
            else:
                fixed = [KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z]
                if bc == "clamped":
                    fixed += [KM.ROTATION_X, KM.ROTATION_Y, KM.ROTATION_Z]
                for node in mp.GetSubModelPart("Rim").Nodes:
                    for var in fixed:
                        node.Fix(var)
                        node.SetSolutionStepValue(var, 0, 0.0)
                if bc == "hss":
                    # hard simple support: theta . n = 0 at each rim node (n = outward conormal), as a master-slave
                    # constraint with the rotation component of largest |n_i| as slave
                    rot = [KM.ROTATION_X, KM.ROTATION_Y, KM.ROTATION_Z]
                    cid = 1
                    for node in mp.GetSubModelPart("Rim").Nodes:
                        s, y = pc.to_param(node.X0, node.Y0, node.Z0)
                        n = pc.tangent_outward(s, y)
                        k = max(range(3), key=lambda i: abs(n[i]))
                        others = [i for i in range(3) if i != k]
                        rel = KM.Matrix(1, 2)
                        for c, i in enumerate(others):
                            rel[0, c] = -n[i] / n[k]
                        mp.CreateNewMasterSlaveConstraint("LinearMasterSlaveConstraint", cid,
                                                          [node.GetDof(rot[i]) for i in others], [node.GetDof(rot[k])],
                                                          rel, KM.Vector([0.0]))
                        cid += 1

    sim = Stage(KM.Model(), parameters(method, mesh, materials))
    sim.Run()
    return sim._GetSolver().GetComputingModelPart()


def l2_error(mp, active_only, ref, dump=None):
    tot = 0.0
    rows = []   # 2026-12-11: PATCH_ERR_FIELD=1 dumps per-element (s, y, error^2 contribution, area)
    for e in mp.Elements:
        if active_only and not e.Is(KM.ACTIVE):
            continue
        g = e.GetGeometry()
        p = [np.array([n.X0, n.Y0, n.Z0]) for n in g]
        area = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        uz = [n.GetSolutionStepValue(KM.DISPLACEMENT_Z) for n in g]
        for (a, b, c) in _GP:
            q = a * p[0] + b * p[1] + c * p[2]
            s, y = pc.to_param(*q)
            u_ref = float(ref(s, y))
            if not math.isnan(u_ref):
                e2 = area / 3.0 * (a * uz[0] + b * uz[1] + c * uz[2] - u_ref) ** 2
                tot += e2
                if dump is not None:
                    rows.append((s, y, e2, area / 3.0, a * uz[0] + b * uz[1] + c * uz[2] - u_ref))
    if dump is not None:
        np.save(dump, np.array(rows))
    return math.sqrt(tot)



def install_gap_jumps():
    """SBM_GAP_JUMP=1: Collins' jump-term conditions (as in 5_5_trimmed_panel/run_trimmed_panel.py), 2026-12-09."""
    original = StructuralMechanicsAnalysis.InitializeSolutionStep

    def initialize_solution_step(self):
        mp = self._GetSolver().GetComputingModelPart()
        if not mp.HasSubModelPart("GapJumps"):
            SMA.CreateSbmGapJumpConditions(mp, mp.CreateSubModelPart("GapJumps"))
        original(self)

    StructuralMechanicsAnalysis.InitializeSolutionStep = initialize_solution_step


def main():
    method, bc = sys.argv[1], sys.argv[2]
    if os.environ.get("SBM_GAP_JUMP"):
        install_gap_jumps()
    tag = pc.TTAG + pc.REFTAG + os.environ.get("PATCH_TAG", "")
    os.makedirs(os.path.join(pc.HERE, "results"), exist_ok=True)
    materials = os.path.join(pc.HERE, "results", f"materials_{method}_{bc}{tag}_{os.getpid()}.json")
    write_materials(materials)
    arg = sys.argv[3] if len(sys.argv) > 3 else str(max(pc.LEVELS))
    levels = range(int(arg.split(":")[0]), int(arg.split(":")[1]) + 1) if ":" in arg else range(int(arg) + 1)

    if method == "bodyfitted" and pc.REF_LEVEL in levels:          # reference field
        mp = solve(method, bc, pc.REF_LEVEL, materials)
        pts = [pc.to_param(n.X0, n.Y0, n.Z0) for n in mp.Nodes]
        np.savez(os.path.join(pc.HERE, "results", f"ref_{bc}{pc.TTAG}{pc.REFTAG}.npz"), s=[p[0] for p in pts], y=[p[1] for p in pts],
                 uz=[n.GetSolutionStepValue(KM.DISPLACEMENT_Z) for n in mp.Nodes])
        print(f"[{method} {bc}] reference level {pc.REF_LEVEL} written", flush=True)
        levels = [l for l in levels if l != pc.REF_LEVEL]

    rd = np.load(os.path.join(pc.HERE, "results", f"ref_{bc}{pc.TTAG}{pc.REFTAG}.npz"))
    ref = LinearNDInterpolator(np.column_stack([rd["s"], rd["y"]]), rd["uz"])
    hs, errs = [], []
    for lvl in levels:
        mp = solve(method, bc, lvl, materials)
        dump = os.path.join(pc.HERE, "results", f"errfield_{method}_{bc}{tag}_l{lvl}.npy") if os.environ.get("PATCH_ERR_FIELD") else None
        err = l2_error(mp, method in FTYPE, ref, dump)
        h = 2.0 * pc.cc.A_BOX / (8 * 2 ** lvl) if method in FTYPE else pc.RHO / (4 * 2 ** lvl)
        hs.append(h); errs.append(err)
        print(f"[{method} {bc}{tag}] level {lvl} h={h:.5f} L2={err:.4e}", flush=True)
    rates = [math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(errs) - 1)]
    print(f"[{method} {bc}{tag}] rates = {[round(r, 3) for r in rates]}", flush=True)
    if errs:
        with open(os.path.join(pc.HERE, "results", f"patch_{method}_{bc}{tag}.json"), "w") as f:
            json.dump({"method": method, "bc": bc, "gamma": GAMMA, "h": hs, "errs": errs, "rates": rates}, f, indent=2)


if __name__ == "__main__":
    main()
