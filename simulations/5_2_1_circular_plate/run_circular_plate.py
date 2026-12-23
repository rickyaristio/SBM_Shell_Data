"""
Immersed circular plate: one method, one boundary condition, one thickness, all mesh levels.

Usage: python3 run_circular_plate.py <bodyfitted|mls|taylor|gap> <clamped|ss> <t> [max_level]
Writes results/circle_<method>_<bc>_t<t>.json (h, L2 error of u_z, centre deflection, rates).

  - SBM variants (gamma = 10, DSG shear): structured background mesh circle_sbm_<l>.mdpa, level set
    DISTANCE = R - r (exact signed distance), constrained components [ux,uy,uz,rx,ry,rz] =
    clamped [1,1,1,1,1,1], simply supported [1,1,1,0,0,1] (rotations free, m_rr = 0 natural).
  - bodyfitted (Strong conforming): disk mesh circle_fitted_<l>.mdpa, rim nodes fixed strongly
    (clamped: all six components; simply supported: translations and drilling).
  - Uniform pressure q = 1 in -z via VOLUME_ACCELERATION (DENSITY = q / t).
  - L2 error of u_z against the exact Reissner--Mindlin solution over the computed elements (ACTIVE
    elements for SBM), see circular_plate_setup.l2_error_w.
"""
import json
import math
import os
import sys

import KratosMultiphysics as KM
import KratosMultiphysics.StructuralMechanicsApplication as SMA
import KratosMultiphysics.LinearSolversApplication  # noqa: F401  (pardiso_lu)
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import StructuralMechanicsAnalysis

import numpy as np

import circular_plate_setup as cc

GAMMA = 10.0
FTYPE = {"mls": 0, "taylor": 1, "gap": 2}
MASK = {"clamped": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "ss": [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        "ss0": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]}     # ss0: all rotations free (frame-invariant simple support)
ROT = cc.rotation_matrix()


def parameters(method, mesh, materials):
    sbm = method in FTYPE
    solver = {
        "time_stepping": {"time_step": 1.0},
        "solver_type": "static_shifted_boundary" if sbm else "static",
        "model_part_name": "Structure",
        "domain_size": 3,
        "echo_level": 0,
        "analysis_type": "linear",
        "model_import_settings": {"input_type": "mdpa", "input_filename": mesh},
        "material_import_settings": {"materials_filename": materials},
        "rotation_dofs": True,
        "volumetric_strain_dofs": False,
        "linear_solver_settings": {"solver_type": "pardiso_lu"},
    }
    if sbm:
        solver.update({"conforming_basis": True, "extension_operator_type": os.environ.get("CIRCLE_EXT", "MLS"),
                       "mls_extension_operator_order": 1,
                       "sbm_interface_condition_name": "DisplacementShellShiftedBoundaryCondition"})
    return KM.Parameters(json.dumps({
        "problem_data": {"problem_name": mesh, "parallel_type": "OpenMP", "echo_level": 0,
                         "start_time": 0.0, "end_time": 0.99},
        "solver_settings": solver,
        "processes": {"constraints_process_list": [], "loads_process_list": [{
            "python_module": "assign_vector_by_direction_process", "kratos_module": "KratosMultiphysics",
            "process_name": "AssignVectorByDirectionProcess",
            "Parameters": {"model_part_name": "Structure.Parts_Solid_Structure",
                           "variable_name": "VOLUME_ACCELERATION", "constrained": False, "modulus": 1.0,
                           "direction": list(ROT @ [0.0, 0.0, -1.0]), "interval": [0.0, "End"]}}],
            "list_other_processes": []},
        "output_processes": {},
        "analysis_stage": "KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis"}))


def write_materials(path, t):
    with open(path, "w") as f:
        json.dump({"properties": [{"model_part_name": "Structure.Parts_Solid_Structure", "properties_id": 1,
                                   "Material": {"constitutive_law": {"name": "LinearElasticPlaneStress2DLaw"},
                                                "Variables": {"THICKNESS": t, "YOUNG_MODULUS": cc.E,
                                                              "POISSON_RATIO": cc.NU, "DENSITY": cc.Q / t,
                                                              "PENALTY_COEFFICIENT": GAMMA,
                                                              "SHELL_SHEAR_FORMULATION": 0},
                                                "Tables": {}}}]}, f, indent=2)


def run_level(method, bc, t, level, materials):
    sbm = method in FTYPE
    mesh = os.path.join(os.environ.get("CIRCLE_MESH_DIR", cc.HERE), f"circle_{'sbm' if sbm else 'fitted'}_{level}")

    class Stage(StructuralMechanicsAnalysis):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:     # rigid rotation (CIRCLE_ROT)
                x = ROT @ [node.X0, node.Y0, node.Z0]
                node.X0, node.Y0, node.Z0 = x
                node.X, node.Y, node.Z = x
            if sbm:
                for node in self._GetSolver().GetComputingModelPart().Nodes:
                    xl = ROT.T @ [node.X, node.Y, node.Z]                # plate-local coordinates
                    r = math.hypot(xl[0], xl[1])
                    node.SetSolutionStepValue(KM.DISTANCE, 0, cc.R - r)
                    # outward closest-point direction (used by the element with SBM_NODAL_SHIFT=1)
                    node.SetValue(KM.NORMAL, list(ROT @ [xl[0] / r, xl[1] / r, 0.0]) if r > 0.0 else [0.0, 0.0, 0.0])

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            if sbm:
                for cond in mp.GetSubModelPart("shifted_boundary").Conditions:
                    cond.SetValue(KM.DISPLACEMENT, [0.0, 0.0, 0.0])
                mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, FTYPE[method])
                mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KM.Vector(MASK[bc]))
            else:
                fixed = ([KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z, KM.ROTATION_X, KM.ROTATION_Y,
                          KM.ROTATION_Z] if bc == "clamped" else
                         [KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z, KM.ROTATION_Z] if bc == "ss" else
                         [KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z])
                for node in mp.GetSubModelPart("Rim").Nodes:
                    for var in fixed:
                        node.Fix(var)
                        node.SetSolutionStepValue(var, 0, 0.0)

    sim = Stage(KM.Model(), parameters(method, mesh, materials))
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    if os.environ.get("CIRCLE_CAPTURE"):          # save the field for the jump analysis (jump_size.py)
        import numpy as np
        nodes = list(mp.Nodes)
        idx = {n.Id: i for i, n in enumerate(nodes)}
        np.savez(os.path.join(cc.HERE, "results", f"field_{method}_{bc}_t{t:g}{os.environ.get('CIRCLE_TAG', '')}_l{level}.npz"),
                 xyz=np.array([[n.X0, n.Y0, n.Z0] for n in nodes]),
                 disp=np.array([list(n.GetSolutionStepValue(KM.DISPLACEMENT)) for n in nodes]),
                 rot=np.array([list(n.GetSolutionStepValue(KM.ROTATION)) for n in nodes]),
                 dist=np.array([n.GetSolutionStepValue(KM.DISTANCE) if sbm else 0.0 for n in nodes]),
                 tris=np.array([[idx[g.Id] for g in e.GetGeometry()] for e in mp.Elements]),
                 active=np.array([e.Is(KM.ACTIVE) for e in mp.Elements]))
    err = cc.l2_error_w(mp, t, bc, active_only=sbm, rot=ROT)
    centre = min(mp.Nodes, key=lambda n: math.dist((n.X0, n.Y0, n.Z0), (0.0, 0.0, 0.0)))
    w_c = -(ROT.T @ list(centre.GetSolutionStepValue(KM.DISPLACEMENT)))[2]
    return err, w_c, math.dist((centre.X0, centre.Y0, centre.Z0), (0.0, 0.0, 0.0))


def install_gap_jumps():
    """SBM_GAP_JUMP=1: Collins' jump-term conditions (test implementation), created before the first solve."""
    original = StructuralMechanicsAnalysis.InitializeSolutionStep

    def initialize_solution_step(self):
        mp = self._GetSolver().GetComputingModelPart()
        if not mp.HasSubModelPart("GapJumps"):
            SMA.CreateSbmGapJumpConditions(mp, mp.CreateSubModelPart("GapJumps"))
        original(self)

    StructuralMechanicsAnalysis.InitializeSolutionStep = initialize_solution_step


def main():
    method, bc, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
    if os.environ.get("SBM_GAP_JUMP"):
        install_gap_jumps()
    if len(sys.argv) > 4 and ":" in sys.argv[4]:        # level range a:b (e.g. 6:6 for one extra level)
        lo, hi = map(int, sys.argv[4].split(":"))
        levels = range(lo, hi + 1)
    else:
        levels = range(int(sys.argv[4]) + 1) if len(sys.argv) > 4 else cc.LEVELS
    os.makedirs(os.path.join(cc.HERE, "results"), exist_ok=True)
    materials = os.path.join(cc.HERE, "results", f"materials_{method}_{bc}_t{t:g}{os.environ.get('CIRCLE_TAG', '')}_{os.getpid()}.json")
    write_materials(materials, t)
    hs, errs, wc = [], [], []
    for lvl in levels:
        err, w, r_c = run_level(method, bc, t, lvl, materials)
        h = (2.0 * cc.A_BOX / (8 * 2 ** lvl)) if method in FTYPE else cc.R / (4 * 2 ** lvl)
        hs.append(h); errs.append(err); wc.append(w)
        print(f"[{method} {bc} t={t:g}] level {lvl} h={h:.5f} L2={err:.4e} w_centre={w:.6e} "
              f"(exact {cc.exact_w(r_c, t, bc):.6e} at r={r_c:.3g})", flush=True)
    if len(sys.argv) > 4 and ":" in sys.argv[4]:
        os.environ["CIRCLE_TAG"] = os.environ.get("CIRCLE_TAG", "") + f"_L{sys.argv[4].replace(':', '-')}"
    rates = [math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1]) for i in range(len(errs) - 1)]
    print(f"[{method} {bc} t={t:g}] rates = {[round(r, 3) for r in rates]}", flush=True)
    tag = os.environ.get("CIRCLE_TAG", "")
    with open(os.path.join(cc.HERE, "results", f"circle_{method}_{bc}_t{t:g}{tag}.json"), "w") as f:
        json.dump({"method": method, "bc": bc, "t": t, "gamma": GAMMA, "h": hs, "errs": errs,
                   "w_centre": wc, "w_centre_exact": cc.exact_w(0.0, t, bc), "rates": rates}, f, indent=2)


if __name__ == "__main__":
    main()
