"""
Raasch hook: everything for Body_fitted in one script. Runs N=2..256, writes
table_uA_bodyfitted.csv/json (tip deflection u_A vs N) and figure_uA_bodyfitted.png/pdf.

Geometry: two tangent-continuous circular arcs with opposite curvature (a genuine
curvature-reversal hook), lying in the XY plane, extruded in Z by width B=20.
R1=14, theta1=60deg, R2=46, theta2=150deg, thickness t=2.0, E=3300, nu=0.3.
Clamped at the R1 (tight-curvature) end; P=1.0 unit shear traction uniformly
distributed across the width at the free tip A, acting perpendicular to the
arc plane (global Z). Reference u_A = 4.82482 (MITC9, N=64) -- MITC3+/MITC4+
paper Sec. 3.6 / Fig. 15, ref [30] therein.

Run standalone: python3 run_all.py
"""
import csv
import importlib
import json
import os

import numpy as np
import KratosMultiphysics
import KratosMultiphysics.LinearSolversApplication  # noqa: F401
import KratosMultiphysics.StructuralMechanicsApplication as SMA
from generate_mesh import generate_body_fitted

N_VECT = [2, 4, 8, 16, 32, 64, 128, 256]
W_REF = 4.82482
B_WIDTH = 20.0
P_TOTAL = 1.0
Z_ROT = 5e-2
COLOR = "#D55E00"
LABEL = "Body_fitted"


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


def run_fitted(mesh_file, N, shear_formulation=0, z_rot=Z_ROT):
    with open("ProjectParameters.json", 'r') as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    parameters["problem_data"]["problem_name"].SetString(mesh_file)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_file)

    analysis_stage_module = importlib.import_module(parameters["analysis_stage"].GetString())
    analysis_stage_class = getattr(analysis_stage_module, "StructuralMechanicsAnalysis")

    class Stage(analysis_stage_class):
        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            mp.GetProperties(1).SetValue(SMA.SHELL_DRILLING_STIFFNESS_MULTIPLIER, z_rot)
            _apply_tip_load(mp, N)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    ref_node = list(mp.GetSubModelPart("GENERIC_ref_node").Nodes)[0]
    return ref_node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z)


def main():
    if not os.path.exists("hook_fitted_2.mdpa"):
        for N in N_VECT:
            generate_body_fitted(N, f"hook_fitted_{N}.mdpa")

    uA = []
    for N in N_VECT:
        w = run_fitted(f"hook_fitted_{N}", N)
        uA.append(w)
        print(f"[{LABEL}] N={N:4d}  u_A={w:.6f}  ratio={w / W_REF:.4f}", flush=True)

    with open("table_uA_bodyfitted.json", "w") as f:
        json.dump({"n_vect": N_VECT, "uA": uA, "w_ref": W_REF}, f, indent=2)
    with open("table_uA_bodyfitted.csv", "w", newline="") as f:
        csv.writer(f).writerows([["N", "u_A", "ratio"]] + [[n, f"{w:.6f}", f"{w / W_REF:.4f}"] for n, w in zip(N_VECT, uA)])
    print("Wrote table_uA_bodyfitted.json/csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.axhline(W_REF, color="black", linestyle="--", linewidth=1.6, label="Reference")
    ax.semilogx(N_VECT, uA, marker="x", markersize=8, linewidth=1.8, base=2, color=COLOR, label=LABEL)
    ax.set_xlabel("N (mesh refinement)")
    ax.set_ylabel(r"$u_A$ (in)")
    ax.set_xticks(N_VECT)
    ax.get_xaxis().set_major_formatter(mticker.FixedFormatter([str(n) for n in N_VECT]))
    ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax.legend(loc="best", frameon=True, edgecolor="black")
    ax.set_title(f"Raasch Hook -- {LABEL}")
    fig.tight_layout()
    fig.savefig("figure_uA_bodyfitted.png", dpi=200)
    fig.savefig("figure_uA_bodyfitted.pdf")
    plt.close(fig)
    print("Wrote figure_uA_bodyfitted.png/pdf")


if __name__ == "__main__":
    main()
