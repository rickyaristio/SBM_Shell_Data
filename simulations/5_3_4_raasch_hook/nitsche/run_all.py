"""
Raasch hook: everything for Nitsche (immersed clamped end) in one script. Runs
N=2..256, writes table_uA_nitsche.csv/json (tip deflection u_A vs N) and
figure_uA_nitsche.png/pdf.

Geometry: two tangent-continuous circular arcs with opposite curvature (a genuine
curvature-reversal hook), lying in the XY plane, extruded in Z by width B=20.
R1=14, theta1=60deg, R2=46, theta2=150deg, thickness t=2.0, E=3300, nu=0.3.
Clamped (immersed, via DISTANCE) at the R1 (tight-curvature) end; P=1.0 unit
shear traction uniformly distributed across the width at the free tip A, acting
perpendicular to the arc plane (global Z). Reference u_A = 4.82482 (MITC9, N=64).

Previously omitted from the combined figure as "singular on the tight R1=14
clamped end" (nan at every N -- see nitsche_test.log) -- that was the same
2-layer MLS-cloud defect fixed project-wide this session (see
sbm_mls_layer_count_root_cause memory note); with the 1-layer cloud this
converges cleanly and matches Body_fitted/SBM_Taylor/SBM_Gap almost exactly.

Run standalone: python3 run_all.py
"""
import csv
import importlib
import json
import math
import os

import numpy as np
import KratosMultiphysics
import KratosMultiphysics.LinearSolversApplication  # noqa: F401
import KratosMultiphysics.StructuralMechanicsApplication as SMA
from generate_mesh import R1, R2, THETA1, THETA2, generate_nitsche

GAMMA = 100.0  # Nitsche/SBM penalty coefficient (dimensionless); overridden to 10 by ../../run_shell_benchmark.py
N_VECT = [2, 4, 8, 16, 32, 64, 128, 256]
W_REF = 4.82482
B_WIDTH = 20.0
P_TOTAL = 1.0
Z_ROT = 5e-2
COLOR = "#1F7A4D"
LABEL = "Nitsche_conforming"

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


def run_nitsche(mesh_file, N, shear_formulation=0, z_rot=Z_ROT):
    epsilon = 2.0e-4 * R1
    with open("ProjectParameters.json", 'r') as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    parameters["problem_data"]["problem_name"].SetString(mesh_file)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_file)

    analysis_stage_module = importlib.import_module(parameters["analysis_stage"].GetString())
    analysis_stage_class = getattr(analysis_stage_module, "StructuralMechanicsAnalysis")

    class Stage(analysis_stage_class):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, clamped_distance(node.X, node.Y) - epsilon)

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                condition.SetValue(KratosMultiphysics.ROTATION, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0] * 6))
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            mp.GetProperties(1).SetValue(SMA.SHELL_DRILLING_STIFFNESS_MULTIPLIER, z_rot)
            mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, GAMMA)
            _apply_tip_load(mp, N)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    ref_node = list(mp.GetSubModelPart("GENERIC_ref_node").Nodes)[0]
    return ref_node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z)


def main():
    if not os.path.exists("hook_nitsche_2.mdpa"):
        for N in N_VECT:
            generate_nitsche(N, f"hook_nitsche_{N}.mdpa")

    uA = []
    for N in N_VECT:
        w = run_nitsche(f"hook_nitsche_{N}", N)
        uA.append(w)
        print(f"[{LABEL}] N={N:4d}  u_A={w:.6f}  ratio={w / W_REF:.4f}", flush=True)

    with open("table_uA_nitsche.json", "w") as f:
        json.dump({"n_vect": N_VECT, "uA": uA, "w_ref": W_REF}, f, indent=2)
    with open("table_uA_nitsche.csv", "w", newline="") as f:
        csv.writer(f).writerows([["N", "u_A", "ratio"]] + [[n, f"{w:.6f}", f"{w / W_REF:.4f}"] for n, w in zip(N_VECT, uA)])
    print("Wrote table_uA_nitsche.json/csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.axhline(W_REF, color="black", linestyle="--", linewidth=1.6, label="Reference")
    ax.semilogx(N_VECT, uA, marker="v", markersize=8, linewidth=2.0, base=2, color=COLOR, label=LABEL)
    ax.set_xlabel("N (mesh refinement)")
    ax.set_ylabel(r"$u_A$ (in)")
    ax.set_xticks(N_VECT)
    ax.get_xaxis().set_major_formatter(mticker.FixedFormatter([str(n) for n in N_VECT]))
    ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax.legend(loc="best", frameon=True, edgecolor="black")
    ax.set_title(f"Raasch Hook -- {LABEL}")
    fig.tight_layout()
    fig.savefig("figure_uA_nitsche.png", dpi=200)
    fig.savefig("figure_uA_nitsche.pdf")
    plt.close(fig)
    print("Wrote figure_uA_nitsche.png/pdf")


if __name__ == "__main__":
    main()
