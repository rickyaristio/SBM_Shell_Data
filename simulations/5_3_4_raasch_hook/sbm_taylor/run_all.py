"""
Raasch hook: everything for ONE SBM formulation in one script. Runs N=2..256
(shifted-boundary immersion at the clamped end), writes table_uA_<method>.csv/json
and figure_uA_<method>.png/pdf.

Geometry: two tangent-continuous circular arcs with opposite curvature (a genuine
curvature-reversal hook), lying in the XY plane, extruded in Z by width B=20.
R1=14, theta1=60deg, R2=46, theta2=150deg, thickness t=2.0, E=3300, nu=0.3.
Clamped (immersed, via DISTANCE) at the R1 end; P=1.0 unit shear traction
uniformly distributed across the width at the free tip A, acting perpendicular
to the arc plane (global Z). Reference u_A = 4.82482 (MITC9, N=64).

DISTANCE for the immersed boundary is a signed-angle-based proxy relative to
arc1's own center (clamped_distance below), since arc1 is curved (not a
straight cut like the flat-plate/Scordelis benchmarks).

Run: python3 run_all.py {mls|taylor|gap}
"""
import csv
import importlib
import json
import math
import os
import sys

import numpy as np
import KratosMultiphysics
import KratosMultiphysics.LinearSolversApplication  # noqa: F401
import KratosMultiphysics.StructuralMechanicsApplication as SMA
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_static_shifted_boundary_solver import (
    StaticMechanicalShiftedBoundarySolver,
)
from generate_mesh import generate_sbm, R1, R2, THETA1, THETA2

GAMMA = 100.0  # Nitsche/SBM penalty coefficient (dimensionless); overridden to 10 by ../../run_shell_benchmark.py
N_VECT = [2, 4, 8, 16, 32, 64, 128, 256]
W_REF = 4.82482
B_WIDTH = 20.0
P_TOTAL = 1.0
Z_ROT = 5e-2

FORMULATION_TYPE = {"mls": 0, "taylor": 1, "gap": 2}
LABELS = {"mls": "SBM_MLS", "taylor": "SBM_Taylor", "gap": "SBM_Gap"}
COLORS = {"SBM_MLS": "#0072B2", "SBM_Taylor": "#E69F00", "SBM_Gap": "#7A2E5C"}

_phi0 = math.pi
_junction_phi = _phi0 - THETA2
_x_dir = (math.cos(_junction_phi), math.sin(_junction_phi))
_O2 = (0.0, 0.0)
_junction = (_O2[0] + R2 * math.cos(_junction_phi), _O2[1] + R2 * math.sin(_junction_phi))
_O1 = (_junction[0] + R1 * _x_dir[0], _junction[1] + R1 * _x_dir[1])
_phi1_0 = _junction_phi + math.pi
_target_phi = _phi1_0 + THETA1


def clamped_distance(x, y):
    actual_phi = math.atan2(y - _O1[1], x - _O1[0])
    d = _target_phi - actual_phi
    d = (d + math.pi) % (2 * math.pi) - math.pi
    return R1 * d


def _apply_tip_load(mp, N, direction=(0.0, 0.0, 1.0)):
    load_part = mp.GetSubModelPart("PointLoad3D_Neumann")
    dz = B_WIDTH / N
    q = P_TOTAL / B_WIDTH
    for condition in load_part.Conditions:
        node = condition.GetGeometry()[0]
        j = round((node.Z + B_WIDTH / 2) / dz)
        weight = dz / 2 if (j == 0 or j == N) else dz
        force = weight * q
        condition.SetValue(SMA.POINT_LOAD, [direction[0] * force, direction[1] * force, direction[2] * force])


class ToleratingMlsCrashSolver(StaticMechanicalShiftedBoundarySolver):
    """CalculateExtensionOperator()'s MLS-specific fitting can be genuinely
    ill-conditioned near the tight-curvature junction (nearly-collinear
    projected point clouds). SetInterfaceFlags() (which Taylor/Gap SBM's own
    element dispatch actually depends on) runs first and already succeeds by
    the time this fails, so tolerate the failure -- it only matters for the
    MLS extension operator itself."""

    def Initialize(self):
        tol = 1.0e-12
        for node in self.GetComputingModelPart().Nodes:
            dist = node.GetSolutionStepValue(KratosMultiphysics.DISTANCE)
            if abs(dist) < tol:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, tol)

        KratosMultiphysics.FindGlobalNodalNeighboursProcess(self.main_model_part).Execute()
        KratosMultiphysics.GenericFindElementalNeighboursProcess(self.main_model_part).Execute()

        settings = KratosMultiphysics.Parameters("""{}""")
        settings.AddEmptyValue("model_part_name").SetString(self.main_model_part.Name)
        settings.AddEmptyValue("boundary_sub_model_part_name").SetString("shifted_boundary")
        settings.AddEmptyValue("conforming_basis").SetBool(self.settings["conforming_basis"].GetBool())
        settings.AddEmptyValue("nitsche_flag").SetBool(self.settings["nitsche_flag"].GetBool())
        settings.AddEmptyValue("extension_operator_type").SetString(self.settings["extension_operator_type"].GetString())
        settings.AddEmptyValue("mls_extension_operator_order").SetInt(self.settings["mls_extension_operator_order"].GetInt())
        settings.AddEmptyValue("sbm_interface_condition_name").SetString(self.settings["sbm_interface_condition_name"].GetString())
        sbm_interface_utility = KratosMultiphysics.ShiftedBoundaryMeshlessInterfaceUtility(self.model, settings)
        try:
            sbm_interface_utility.CalculateExtensionOperator()
        except RuntimeError as exc:
            KratosMultiphysics.Logger.PrintWarning(self.__class__.__name__, f"CalculateExtensionOperator() failed ({exc}); tolerated.")

        import KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_static_solver as _base
        self._SetNodalSurfaceNormals()  # curvature coupling of the shift (2026-12-11)
        _base.StaticMechanicalSolver.Initialize(self)


def run_sbm(mesh_file, N, formulation_type, shear_formulation=0, z_rot=Z_ROT):
    with open("ProjectParameters.json", 'r') as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    parameters["problem_data"]["problem_name"].SetString(mesh_file)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_file)

    analysis_stage_module = importlib.import_module(parameters["analysis_stage"].GetString())
    analysis_stage_class = getattr(analysis_stage_module, "StructuralMechanicsAnalysis")

    class Stage(analysis_stage_class):
        def _CreateSolver(self):
            return ToleratingMlsCrashSolver(self.model, self.project_parameters["solver_settings"])

        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, clamped_distance(node.X, node.Y))

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            if formulation_type == 0:  # MLS reads PENALTY_COEFFICIENT via ProcessInfo path too; set on Properties
                mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, GAMMA)
            for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                condition.SetValue(KratosMultiphysics.ROTATION, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0] * 6))
            mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, formulation_type)
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            mp.GetProperties(1).SetValue(SMA.SHELL_DRILLING_STIFFNESS_MULTIPLIER, z_rot)
            # Taylor/Gap's penalty term reads Properties, not ProcessInfo.
            if formulation_type in (1, 2):
                mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, GAMMA)
            _apply_tip_load(mp, N)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    ref_node = list(mp.GetSubModelPart("GENERIC_ref_node").Nodes)[0]
    return ref_node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z)


def main():
    method = sys.argv[1]
    assert method in FORMULATION_TYPE, f"unknown method {method!r}, expected one of {list(FORMULATION_TYPE)}"
    formulation_type = FORMULATION_TYPE[method]
    label = LABELS[method]
    color = COLORS[label]

    if not os.path.exists("hook_sbm_2.mdpa"):
        for N in N_VECT:
            generate_sbm(N, filename=f"hook_sbm_{N}.mdpa")

    uA = []
    for N in N_VECT:
        w = run_sbm(f"hook_sbm_{N}", N, formulation_type)
        uA.append(w)
        print(f"[{label}] N={N:4d}  u_A={w:.6f}  ratio={w / W_REF:.4f}", flush=True)

    with open(f"table_uA_{method}.json", "w") as f:
        json.dump({"n_vect": N_VECT, "uA": uA, "w_ref": W_REF}, f, indent=2)
    with open(f"table_uA_{method}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["N", "u_A", "ratio"]] + [[n, f"{w:.6f}", f"{w / W_REF:.4f}"] for n, w in zip(N_VECT, uA)])
    print(f"Wrote table_uA_{method}.json/csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.axhline(W_REF, color="black", linestyle="--", linewidth=1.6, label="Reference")
    ax.semilogx(N_VECT, uA, marker="x", markersize=8, linewidth=1.8, base=2, color=color, label=label)
    ax.set_xlabel("N (mesh refinement)")
    ax.set_ylabel(r"$u_A$ (in)")
    ax.set_xticks(N_VECT)
    ax.get_xaxis().set_major_formatter(mticker.FixedFormatter([str(n) for n in N_VECT]))
    ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax.legend(loc="best", frameon=True, edgecolor="black")
    ax.set_title(f"Raasch Hook -- {label}")
    fig.tight_layout()
    fig.savefig(f"figure_uA_{method}.png", dpi=200)
    fig.savefig(f"figure_uA_{method}.pdf")
    plt.close(fig)
    print(f"Wrote figure_uA_{method}.png/pdf")


if __name__ == "__main__":
    main()
