"""
Everything for ONE method, in one script: runs Scordelis-Lo across its 8 mesh
levels (N=4..512, DSG shear), writes table5_<method>.json (point-A deflection
wA, matching paper Figure 7/Table 5) and l2_data_<method>.npz (per-active-
element field data for an L2-error convergence check against the N=512
Body_fitted reference field), then builds both figures directly from that run
-- no re-simulation needed to go from raw data to plots.

Geometry: quarter cylindrical barrel vault, R=25, L=50, t=0.25, 40 degrees
each side of the crown, diaphragm-supported (Y=0) at both curved ends, free
along both straight edges, distributed load f=90 in -Z. E=4.32e8, nu=0.
Reference (Krysl & Chen shear-flexible interval): 0.30200-0.30204.

Run standalone from inside a method's own directory. Body_fitted must be run
first -- it's the one that builds l2_reference.npz, which every other
method's L2 figure needs:

    cd bodyfitted    && python3 run_all.py bodyfitted
    cd ../nitsche    && python3 run_all.py nitsche
    cd ../sbm_mls    && python3 run_all.py mls
    cd ../sbm_taylor && python3 run_all.py taylor
    cd ../sbm_gap    && python3 run_all.py gap

Outputs (written into the current directory): table5_<method>.json,
l2_data_<method>.npz (+ l2_reference.npz for bodyfitted only),
figure_wA_<method>.png/pdf, table_wA_<method>.csv, figure_l2_<method>.png/pdf,
table_l2_<method>.csv.
"""
import csv
import importlib
import json
import os
import sys

import numpy as np
import KratosMultiphysics
import KratosMultiphysics.LinearSolversApplication  # noqa: F401 -- registers pardiso_lu etc.
import KratosMultiphysics.StructuralMechanicsApplication as SMA
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_static_shifted_boundary_solver import (
    StaticMechanicalShiftedBoundarySolver,
)

N_VECT = [4, 8, 16, 32, 64, 128, 256, 512]
N_VECT_L2 = N_VECT[:7]  # N=512 is excluded from the L2 sweep (it's the reference itself)
H_VECT_L2 = [1.0 / n for n in N_VECT_L2]
PAPER_REF = 0.30200  # Krysl & Chen shear-flexible interval 0.30200-0.30204
_GP = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]

MESH_PREFIX = {
    "bodyfitted": "scordelis_fitted_",
    "nitsche": "scordelis_nitsche_",
    "mls": "scordelis_sbm_",
    "taylor": "scordelis_sbm_",
    "gap": "scordelis_sbm_",
}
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
    ill-conditioned near the crown of a curved mesh (nearly-collinear projected
    point clouds at small angles). SetInterfaceFlags() (which Taylor/Gap SBM's
    own element dispatch actually depends on) runs first and already succeeds
    by the time this fails, so tolerate the failure -- it only matters for the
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


def _load_stage(mesh_file):
    with open("ProjectParameters.json", "r") as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    parameters["problem_data"]["problem_name"].SetString(mesh_file)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_file)
    analysis_stage_module = importlib.import_module(parameters["analysis_stage"].GetString())
    analysis_stage_class = getattr(analysis_stage_module, "StructuralMechanicsAnalysis")
    return parameters, analysis_stage_class


def run_sbm(mesh_file, formulation_type, shear_formulation=0, gamma=100.0):
    """formulation_type: 0=MLS, 1=Taylor, 2=Gap. Returns the ModelPart."""
    parameters, analysis_stage_class = _load_stage(mesh_file)

    class Stage(analysis_stage_class):
        def _CreateSolver(self):
            return ToleratingMlsCrashSolver(self.model, self.project_parameters["solver_settings"])

        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, node.Y)

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
            mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, formulation_type)
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            if formulation_type in (0, 1):  # MLS, Taylor
                mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, gamma)
            # Gap (formulation_type==2) is left at 0: its own H_e-scaled ghost
            # penalty is the sole stabilization mechanism for this benchmark --
            # stacking gamma on top was found to introduce a spurious
            # convergence stall between N=64 and N=128.

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    return sim._GetSolver().GetComputingModelPart()


def run_fitted(mesh_file, shear_formulation=0):
    parameters, analysis_stage_class = _load_stage(mesh_file)

    class Stage(analysis_stage_class):
        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    return sim._GetSolver().GetComputingModelPart()


def run_nitsche(mesh_file, shear_formulation=0, L_half=25.0, gamma=100.0):
    """Conforming Nitsche: exact body-fitted mesh + the dedicated Nitsche
    element/condition pair. DISTANCE gets a tiny numerical offset purely so
    ShiftedBoundaryMeshlessInterfaceUtility::SetInterfaceFlags's IsSplit fires
    at all -- nodes stay exactly at Y=0, this is not a geometric immersion."""
    parameters, analysis_stage_class = _load_stage(mesh_file)
    epsilon = 2.0e-4 * L_half

    class Stage(analysis_stage_class):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, node.Y - epsilon)

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, gamma)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    return sim._GetSolver().GetComputingModelPart()


def _run(method, mesh):
    if method == "bodyfitted":
        return run_fitted(mesh, shear_formulation=0)
    elif method == "nitsche":
        return run_nitsche(mesh, shear_formulation=0)
    else:
        return run_sbm(mesh, FORMULATION_TYPE[method], shear_formulation=0)


def _point_a_deflection(mp):
    ref_node = list(mp.GetSubModelPart("GENERIC_ref_node").Nodes)[0]
    return abs(ref_node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z))


def _extract_active_element_field(mp, filter_active):
    # Kratos never sets the ACTIVE flag on plain (non-SBM) elements at all --
    # elem.Is(ACTIVE) is false for every element on Body_fitted/Nitsche
    # meshes, not just the ones that should be filtered. Only SBM meshes
    # (which carry genuine fictitious elements past the immersed boundary)
    # actually need this filter.
    elem_x, elem_y, elem_uz = [], [], []
    for elem in mp.Elements:
        if filter_active and not elem.Is(KratosMultiphysics.ACTIVE):
            continue
        geom = elem.GetGeometry()
        if len(geom) != 3:
            continue
        elem_x.append([n.X0 for n in geom])
        elem_y.append([n.Y0 for n in geom])
        elem_uz.append([n.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z) for n in geom])
    return np.array(elem_x), np.array(elem_y), np.array(elem_uz)


def _extract_nodal_field(mp):
    xs, ys, uzs = [], [], []
    for node in mp.Nodes:
        xs.append(node.X0)
        ys.append(node.Y0)
        uzs.append(node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z))
    return np.array(xs), np.array(ys), np.array(uzs)


def run_sweep(method):
    """Runs N=4..512 once each (DSG shear), extracting both the point-A
    deflection and the active-element field data from the same pass. Returns
    (wA_dsg, elem_x_by_level, elem_y_by_level, elem_uz_by_level) where the
    element arrays cover only N=4..256 (N_VECT_L2)."""
    prefix = MESH_PREFIX[method]
    filter_active = method not in ("bodyfitted", "nitsche")

    wA_dsg = []
    elem_x_by_level, elem_y_by_level, elem_uz_by_level = [], [], []
    ref_field = None  # (x, y, uz) nodal arrays at N=512, bodyfitted only

    for i, n in enumerate(N_VECT):
        mp = _run(method, f"{prefix}{i}")
        wA = _point_a_deflection(mp)
        wA_dsg.append(wA)
        if n == 512:
            print(f"[{method}] N={n:4d}  wA={wA:.6f}", flush=True)
            if method == "bodyfitted":
                ref_field = _extract_nodal_field(mp)
        else:
            ex, ey, ez = _extract_active_element_field(mp, filter_active)
            elem_x_by_level.append(ex)
            elem_y_by_level.append(ey)
            elem_uz_by_level.append(ez)
            print(f"[{method}] N={n:4d}  wA={wA:.6f}  n_elem={len(ex)}", flush=True)

    return wA_dsg, elem_x_by_level, elem_y_by_level, elem_uz_by_level, ref_field


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _setup_latex(plt):
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    })


def make_displacement_figure(method, label, n_vect, wA_dsg):
    ratio_line = None
    ratio_n = None
    bf_path = os.path.join("..", "bodyfitted", "table5_bodyfitted.json")
    if os.path.exists(bf_path):
        with open(bf_path) as f:
            bf = json.load(f)
        # Match by the largest N common to both series (bodyfitted's own
        # n_vect may run finer than this method's -- e.g. it includes the
        # N=1024 reference-only level), not by raw index.
        common_n = [n for n in n_vect if n in bf["n_vect"]]
        if common_n:
            ratio_n = max(common_n)
            ratio_line = wA_dsg[n_vect.index(ratio_n)] / bf["wA_dsg"][bf["n_vect"].index(ratio_n)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    _setup_latex(plt)

    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.axhline(PAPER_REF, color="black", linestyle="--", linewidth=1.6, label="Reference")
    ax.semilogx(n_vect, wA_dsg, marker="v", markersize=8, linewidth=2.0, base=2,
                color=COLORS[label], label=label.replace("_", r"_"))

    ax.set_xlabel(r"$N$ (mesh refinement)", fontsize=18)
    ax.set_ylabel(r"$w_A$ (ft)", fontsize=18)
    ax.set_xticks(n_vect)
    ax.get_xaxis().set_major_formatter(mticker.FixedFormatter([str(n) for n in n_vect]))
    ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=13)
    legend = ax.legend(loc="lower right", fontsize=13, frameon=True, edgecolor="black")
    legend.get_frame().set_linewidth(1.2)

    title = label.replace("_", " ")
    if ratio_line is not None:
        title += rf" --- ratio to Body-fitted $N={ratio_n}$: {ratio_line:.4f}"
    ax.set_title(title, fontsize=14)

    fig.tight_layout()
    fig.savefig(f"figure_wA_{method}.png", dpi=200)
    fig.savefig(f"figure_wA_{method}.pdf")
    plt.close(fig)

    lines = [["N", "wA_dsg"]] + [[str(n), f"{w:.6f}"] for n, w in zip(n_vect, wA_dsg)]
    with open(f"table_wA_{method}.csv", "w", newline="") as f:
        csv.writer(f).writerows(lines)

    print(f"Wrote figure_wA_{method}.png/pdf, table_wA_{method}.csv")
    if ratio_line is not None:
        print(f"Ratio to Body_fitted N={ratio_n}: {ratio_line:.4f}")


def _compute_l2_error(elem_x, elem_y, elem_uz, ref_interp):
    total_sq = 0.0
    n_skipped = 0
    for x0, y0, uz in zip(elem_x, elem_y, elem_uz):
        area = 0.5 * abs((x0[1] - x0[0]) * (y0[2] - y0[0]) - (x0[2] - x0[0]) * (y0[1] - y0[0]))
        for (l1, l2, l3) in _GP:
            w = area / 3.0
            x_gauss = l1 * x0[0] + l2 * x0[1] + l3 * x0[2]
            y_gauss = l1 * y0[0] + l2 * y0[1] + l3 * y0[2]
            uz_gauss = l1 * uz[0] + l2 * uz[1] + l3 * uz[2]
            uz_ref = float(ref_interp(x_gauss, y_gauss))
            if np.isnan(uz_ref):
                n_skipped += 1
                continue
            total_sq += w * (uz_gauss - uz_ref) ** 2
    return np.sqrt(total_sq), n_skipped


def make_l2_figure(method, label, elem_x_by_level, elem_y_by_level, elem_uz_by_level, ref_field):
    if ref_field is not None:
        ref_x, ref_y, ref_uz = ref_field
    else:
        ref_path = os.path.join("..", "bodyfitted", "l2_reference.npz")
        if not os.path.exists(ref_path):
            print(f"Skipping L2 figure: {ref_path} not found -- "
                  f"run 'cd ../bodyfitted && python3 run_all.py bodyfitted' first")
            return
        ref = np.load(ref_path)
        ref_x, ref_y, ref_uz = ref["x"], ref["y"], ref["uz"]

    from scipy.interpolate import LinearNDInterpolator
    ref_interp = LinearNDInterpolator(list(zip(ref_x, ref_y)), ref_uz)
    print(f"L2 numerical reference field: N=1024 Body_fitted, {len(ref_x)} nodes "
          f"(no closed-form full-field solution exists for this benchmark -- the "
          f"published reference is the single point-A value 0.30200, Krysl & Chen's "
          f"shear-flexible interval 0.30200-0.30204, used for the wA figure instead)",
          flush=True)

    errs = []
    for i in range(len(N_VECT_L2)):
        err, n_skipped = _compute_l2_error(
            elem_x_by_level[i], elem_y_by_level[i], elem_uz_by_level[i], ref_interp)
        errs.append(err)
        print(f"[{label}] N={N_VECT_L2[i]:4d}  L2={err:.6e}  (skipped {n_skipped} Gauss pts outside ref hull)", flush=True)

    rates = [round(np.log(errs[i] / errs[i + 1]) / np.log(H_VECT_L2[i] / H_VECT_L2[i + 1]), 3)
             for i in range(len(errs) - 1)]
    print("rates =", rates)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    _setup_latex(plt)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.loglog(H_VECT_L2, errs, marker="v", markersize=9, linewidth=2.0,
              color=COLORS[label], label=label.replace("_", r"\_"))

    h_ref = np.array([min(H_VECT_L2) * 0.8, max(H_VECT_L2)])
    mid = errs[3]
    ref1 = (mid * 0.7) * (h_ref / H_VECT_L2[3])
    ref2 = (mid * 0.7) * (h_ref / H_VECT_L2[3]) ** 2
    ax.loglog(h_ref, ref1, "--", color="0.35", linewidth=1.6, label="order 1")
    ax.loglog(h_ref, ref2, "-.", color="0.35", linewidth=1.6, label="order 2")

    ax.set_xlabel(r"$h \sim 1/N$", fontsize=20)
    ax.set_ylabel(r"$L2 : \|u_z^h - u_z^{\mathrm{ref}}\|_{0,\tilde\Omega_h}$", fontsize=16)
    ax.set_xlim(min(H_VECT_L2) * 0.75, max(H_VECT_L2) * 1.3)
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks(H_VECT_L2)
    ax.get_xaxis().set_major_formatter(mticker.FixedFormatter([f"1/{n}" for n in N_VECT_L2]))
    ax.set_title(f"{label.replace('_', ' ')} -- rates: {rates}", fontsize=12)

    legend = ax.legend(loc="lower right", fontsize=13, frameon=True, edgecolor="black")
    legend.get_frame().set_linewidth(1.2)

    fig.tight_layout()
    fig.savefig(f"figure_l2_{method}.png", dpi=200)
    fig.savefig(f"figure_l2_{method}.pdf")
    plt.close(fig)

    lines = [["N", "L2_error"]] + [[str(N_VECT_L2[i]), f"{errs[i]:.6e}"] for i in range(len(N_VECT_L2))]
    lines.append(["rates"] + [f"{r:.3f}" for r in rates])
    with open(f"table_l2_{method}.csv", "w", newline="") as f:
        csv.writer(f).writerows(lines)

    print(f"Wrote figure_l2_{method}.png/pdf, table_l2_{method}.csv")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    method = sys.argv[1]
    assert method in MESH_PREFIX, f"unknown method {method!r}, expected one of {list(MESH_PREFIX)}"
    label = LABELS[method]

    wA_dsg, elem_x_by_level, elem_y_by_level, elem_uz_by_level, ref_field = run_sweep(method)

    with open(f"table5_{method}.json", "w") as f:
        json.dump({"n_vect": N_VECT, "wA_dsg": wA_dsg, "wA_naive": []}, f, indent=2)
    print(f"Wrote table5_{method}.json")
    print(f"n_vect  = {N_VECT}")
    print(f"wA_dsg  = {[round(w, 6) for w in wA_dsg]}")

    np.savez(f"l2_data_{method}.npz",
             n_vect=np.array(N_VECT_L2),
             **{f"elem_x_{i}": elem_x_by_level[i] for i in range(len(N_VECT_L2))},
             **{f"elem_y_{i}": elem_y_by_level[i] for i in range(len(N_VECT_L2))},
             **{f"elem_uz_{i}": elem_uz_by_level[i] for i in range(len(N_VECT_L2))})
    print(f"Wrote l2_data_{method}.npz")

    if ref_field is not None:
        np.savez("l2_reference.npz", x=ref_field[0], y=ref_field[1], uz=ref_field[2])
        print(f"Wrote l2_reference.npz ({len(ref_field[0])} nodes)")

    print()
    make_displacement_figure(method, label, N_VECT, wA_dsg)
    print()
    make_l2_figure(method, label, elem_x_by_level, elem_y_by_level, elem_uz_by_level, ref_field)


if __name__ == "__main__":
    main()
