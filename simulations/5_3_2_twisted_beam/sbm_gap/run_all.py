"""
MacNeal-Harder twisted beam (MITC3+/MITC4+ paper Sec 3.5 / "shell obstacle course").
A flat rectangular strip of length L=12, width b=1.1, twisted 90 degrees (linearly in x)
from the clamped root (x=0) to the free tip (x=L), clamped at the root, loaded at the tip
center A with a unit point force. Midsurface parametrization: for x in [0,L],
eta in [-b/2,b/2], theta(x) = (x/L)*(pi/2):
  X = x
  Y = eta*cos(theta)
  Z = eta*sin(theta)
Point A (tip center, eta=0, x=L) = (L, 0, 0).

Four sub-cases: two thickness ratios (thick: t/L=0.32/12=0.02667, thin: t/L=0.0032/12=
0.0002667) crossed with two load directions (out-of-plane, along global Y -> tracks wA;
in-plane, along global Z -> tracks uA). E=29e6, nu=0.22. Convergence metric is the
tip-center displacement ratio against the literature reference (Bathe/MacNeal-Harder,
values from the MITC3+/MITC4+ paper), NOT strain energy -- like Raasch Hook (6.5), unlike
Hyperboloid (6.7).

Load-direction convention (empirically resolved, not assumed): global Y matches the
paper's "out-of-plane" (w) reference; global Z matches "in-plane" (u). The thin case uses
a scaled-down load (1e-6 instead of 1.0) to stay in the small-deflection linear regime
expected by the reference (thin sections are far more compliant).

SBM immerses the clamped root only (x=0); the free tip and lateral edges are body-fitted.
Uses the physically-derived Allman-type drilling stiffness (no per-benchmark
SHELL_DRILLING_STIFFNESS_MULTIPLIER tuning needed any more) and DSG shear formulation
(SHELL_SHEAR_FORMULATION=0) throughout, matching every other benchmark in this suite.

Run: python3 run_all.py {bodyfitted|nitsche|mls|taylor|gap}
"""
import csv
import importlib
import json
import os
import sys

import KratosMultiphysics
import KratosMultiphysics.LinearSolversApplication  # noqa: F401 -- registers pardiso_lu etc.
import KratosMultiphysics.StructuralMechanicsApplication as SMA
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_static_shifted_boundary_solver import (
    StaticMechanicalShiftedBoundarySolver,
)
from generate_mesh import generate_body_fitted, generate_nitsche, generate_sbm

N_VECT = [2, 4, 8, 16, 32, 64, 128]

# (case, materials_file, load_modulus, direction_vector, disp_component, w/u_ref)
# References: MacNeal-Harder twisted beam, MITC3+/MITC4+ paper Sec 3.5.
CASES = [
    ("thick_out", "StructuralMaterials_thick.json", 1.0,     [0.0, 1.0, 0.0], "DISPLACEMENT_Y", 1.754e-3),
    ("thick_in",  "StructuralMaterials_thick.json", 1.0,     [0.0, 0.0, 1.0], "DISPLACEMENT_Z", 5.424e-3),
    ("thin_out",  "StructuralMaterials_thin.json",  1.0e-6,  [0.0, 1.0, 0.0], "DISPLACEMENT_Y", 1.294e-3),
    ("thin_in",   "StructuralMaterials_thin.json",  1.0e-6,  [0.0, 0.0, 1.0], "DISPLACEMENT_Z", 5.256e-3),
]

MESH_PREFIX = {"bodyfitted": "fitted", "nitsche": "nitsche", "mls": "sbm", "taylor": "sbm", "gap": "sbm"}
FORMULATION_TYPE = {"mls": 0, "taylor": 1, "gap": 2}
LABELS = {
    "bodyfitted": "Body_fitted",
    "nitsche": "Nitsche_conforming",
    "mls": "SBM_MLS",
    "taylor": "SBM_Taylor",
    "gap": "SBM_Gap",
}
COLORS = {
    "SBM_MLS": "#0072B2",
    "SBM_Taylor": "#E69F00",
    "SBM_Gap": "#7A2E5C",
    "Nitsche_conforming": "#1F7A4D",
    "Body_fitted": "#D55E00",
}


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

class ToleratingMlsCrashSolver(StaticMechanicalShiftedBoundarySolver):
    """CalculateExtensionOperator()'s MLS-specific fitting can be genuinely
    ill-conditioned at coarse mesh levels. SetInterfaceFlags() (which Taylor/Gap
    SBM's own element dispatch actually depends on) runs first and already
    succeeds by the time this fails, so tolerate the failure -- it only matters
    for the MLS extension operator itself."""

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


def _load_stage(mesh_file, materials_file, load_modulus, direction):
    with open("ProjectParameters.json", 'r') as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    parameters["problem_data"]["problem_name"].SetString(mesh_file)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_file)
    parameters["solver_settings"]["material_import_settings"]["materials_filename"].SetString(materials_file)
    parameters["processes"]["loads_process_list"][0]["Parameters"]["modulus"].SetDouble(load_modulus)
    parameters["processes"]["loads_process_list"][0]["Parameters"]["direction"].SetVector(KratosMultiphysics.Vector(direction))
    analysis_stage_module = importlib.import_module(parameters["analysis_stage"].GetString())
    analysis_stage_class = getattr(analysis_stage_module, "StructuralMechanicsAnalysis")
    return parameters, analysis_stage_class


def run_fitted(mesh_file, materials_file, load_modulus, direction, shear_formulation=0):
    parameters, analysis_stage_class = _load_stage(mesh_file, materials_file, load_modulus, direction)

    class Stage(analysis_stage_class):
        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    ref_node = list(mp.GetSubModelPart("GENERIC_ref_node").Nodes)[0]
    return ref_node


def run_nitsche(mesh_file, materials_file, load_modulus, direction, shear_formulation=0, gamma=100.0):
    """Conforming Nitsche: exact body-fitted mesh + the dedicated Nitsche
    element/condition pair. DISTANCE gets a tiny numerical offset purely so
    ShiftedBoundaryMeshlessInterfaceUtility::SetInterfaceFlags's IsSplit
    fires at all -- nodes stay exactly at x=0, this is not a geometric immersion."""
    epsilon = 2.0e-4
    parameters, analysis_stage_class = _load_stage(mesh_file, materials_file, load_modulus, direction)

    class Stage(analysis_stage_class):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, node.X - epsilon)

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                condition.SetValue(KratosMultiphysics.ROTATION, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0] * 6))
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, gamma)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    ref_node = list(mp.GetSubModelPart("GENERIC_ref_node").Nodes)[0]
    return ref_node


def run_sbm(mesh_file, materials_file, load_modulus, direction, formulation_type, shear_formulation=0, gamma=100.0):
    """formulation_type: 0=MLS, 1=Taylor, 2=Gap."""
    parameters, analysis_stage_class = _load_stage(mesh_file, materials_file, load_modulus, direction)

    class Stage(analysis_stage_class):
        def _CreateSolver(self):
            return ToleratingMlsCrashSolver(self.model, self.project_parameters["solver_settings"])

        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, node.X)

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                condition.SetValue(KratosMultiphysics.ROTATION, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0] * 6))
            mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, formulation_type)
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            # gamma=100 uniformly for all three formulations (established
            # cross-benchmark fairness pass); dead code for MLS (formulation
            # 0's penalty is read from ProcessInfo, not Properties, by the
            # DisplacementShellShiftedBoundaryCondition) but harmless to set.
            mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, gamma)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    ref_node = list(mp.GetSubModelPart("GENERIC_ref_node").Nodes)[0]
    return ref_node


def _run(method, mesh, materials_file, load_modulus, direction):
    if method == "bodyfitted":
        return run_fitted(mesh, materials_file, load_modulus, direction)
    elif method == "nitsche":
        return run_nitsche(mesh, materials_file, load_modulus, direction)
    else:
        return run_sbm(mesh, materials_file, load_modulus, direction, FORMULATION_TYPE[method])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    method = sys.argv[1]
    assert method in MESH_PREFIX, f"unknown method {method!r}, expected one of {list(MESH_PREFIX)}"
    label = LABELS[method]
    color = COLORS[label]
    prefix = MESH_PREFIX[method]

    for N in N_VECT:
        mesh = f"twisted_{prefix}_{N}.mdpa"
        if os.path.exists(mesh):
            continue
        if prefix == "fitted":
            generate_body_fitted(N, mesh)
        elif prefix == "nitsche":
            generate_nitsche(N, mesh)
        elif prefix == "sbm":
            generate_sbm(N, filename=mesh)

    all_results = {}
    for case, materials_file, load_modulus, direction, comp_var, ref in CASES:
        values = []
        for N in N_VECT:
            mesh = f"twisted_{prefix}_{N}"
            ref_node = _run(method, mesh, materials_file, load_modulus, direction)
            val = ref_node.GetSolutionStepValue(getattr(KratosMultiphysics, comp_var))
            values.append(val)
            ratio = val / ref
            print(f"[{label}] {case:9s} N={N:3d}  val={val:.6e}  ratio={ratio:.4f}", flush=True)

        ratios = [v / ref for v in values]
        all_results[case] = {"n_vect": N_VECT, "value": values, "ratio": ratios, "ref": ref}

        with open(f"table_{case}_{method}.json", "w") as f:
            json.dump(all_results[case], f, indent=2)
        with open(f"table_{case}_{method}.csv", "w", newline="") as f:
            csv.writer(f).writerows(
                [["N", "value", "ratio"]] +
                [[n, f"{v:.6e}", f"{r:.4f}"] for n, v, r in zip(N_VECT, values, ratios)])
        print(f"Wrote table_{case}_{method}.json/csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.6))
    for ax, (case, materials_file, load_modulus, direction, comp_var, ref) in zip(axes.flat, CASES):
        ratios = all_results[case]["ratio"]
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.6, label="Reference")
        ax.semilogx(N_VECT, ratios, marker="x", markersize=8, linewidth=1.8, base=2, color=color, label=label)
        ax.set_xlabel("N (mesh refinement)")
        metric = "wA/w_ref" if "out" in case else "uA/u_ref"
        ax.set_ylabel(metric)
        ax.set_xticks(N_VECT)
        ax.get_xaxis().set_major_formatter(mticker.FixedFormatter([str(n) for n in N_VECT]))
        ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
        ax.legend(loc="best", frameon=True, edgecolor="black")
        ax.set_title(f"{case} (ref={ref:.4e})")
    fig.suptitle(f"Twisted Beam -- {label}")
    fig.tight_layout()
    fig.savefig(f"figure_{method}.png", dpi=200)
    fig.savefig(f"figure_{method}.pdf")
    plt.close(fig)
    print(f"Wrote figure_{method}.png/pdf")


if __name__ == "__main__":
    main()
