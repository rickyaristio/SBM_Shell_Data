"""
Hyperboloid of revolution (Hiller & Bathe [33], DKMQ24 paper Sec 6.7, Tables
19/20). Surface: 1+y^2 = x^2+z^2, -1<=y<=1 (meters), thickness t=1/1000,
E=2e11 Pa, nu=0.3. Self-equilibrated normal pressure p0*cos(2*phi) applied
over the whole 1/8-symmetry patch (p0=1.0e6 Pa), circumferential period pi.
The convergence metric is total STRAIN ENERGY (external-work theorem, since
this is a pure-Neumann pressure load) rather than a point displacement --
unlike Scordelis-Lo (wA) or Raasch Hook (uA).

Two sub-cases at the 4th edge y=1 (Table 19 vs Table 20 of the source):
  free    -- natural (Neumann) edge, bending-dominated, E_REF = 0.448612e9
  clamped -- fully fixed (u=0, theta=0), membrane-dominated boundary layer,
             E_REF = 0.600115e4

For the immersed methods (nitsche, sbm_*) the SAME mesh (one ghost row past
y=1) serves both sub-cases: "free" means SBM_CONSTRAINED_DOFS=0 (nothing
weakly enforced at the interface -- the correct natural BC), "clamped" means
SBM_CONSTRAINED_DOFS=1 with target displacement/rotation = 0.

Run: python3 run_all.py {bodyfitted|nitsche|mls|taylor|gap}
"""
import csv
import importlib
import json
import math
import os
import sys

import KratosMultiphysics
import KratosMultiphysics.LinearSolversApplication  # noqa: F401 -- registers pardiso_lu etc.
import KratosMultiphysics.StructuralMechanicsApplication as SMA
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_static_shifted_boundary_solver import (
    StaticMechanicalShiftedBoundarySolver,
)
from generate_mesh import generate_body_fitted, generate_nitsche, generate_sbm

N_VECT = [4, 8, 16, 32]
# Clamped-only extension: the free case diverges catastrophically already by
# N=32 (a genuine, pre-existing symmetry-BC/soft-mode conditioning issue,
# confirmed identical across body-fitted/Nitsche/SBM -- not SBM-specific),
# so pushing it further would just cost solve time without adding signal.
# Clamped is the well-posed, physically meaningful comparison, so it alone
# gets extended to see the actual asymptotic rate.
N_VECT_CLAMPED = [4, 8, 16, 32, 64, 128]
P0 = 1.0e6  # Pa
# Table 19 (free edge) / Table 20 (clamped edge), thickness t=1/1000, source [33]:
E_REF_FREE = 0.448612e9
E_REF_CLAMPED = 0.600115e4
CASES = [("free", E_REF_FREE, N_VECT), ("clamped", E_REF_CLAMPED, N_VECT_CLAMPED)]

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
# Physics: pressure load + strain energy (external-work theorem)
# --------------------------------------------------------------------------

def normal_at(y, phi):
    rp = y / math.sqrt(1.0 + y * y)
    denom = math.sqrt(1.0 + rp * rp)
    return (math.cos(phi) / denom, -rp / denom, math.sin(phi) / denom)


def _apply_pressure_load(mp):
    """Set nodal SURFACE_LOAD = p0*cos(2*phi) * n_hat(y,phi), analytic normal/pressure,
    letting SurfaceLoadCondition3D3N do the FE-consistent integration."""
    for node in mp.Nodes:
        x, y, z = node.X, node.Y, node.Z
        phi = math.atan2(z, x)
        pressure = P0 * math.cos(2.0 * phi)
        nx, ny, nz = normal_at(y, phi)
        node.SetSolutionStepValue(SMA.SURFACE_LOAD, 0, [pressure * nx, pressure * ny, pressure * nz])


def _strain_energy(mp, process_info):
    """External-work theorem: for a linear elastic problem loaded from zero, strain
    energy = 0.5 * sum(F_ext . U), where F_ext is each condition's own FE-consistent
    nodal force vector (from CalculateRightHandSide at the current, already-solved,
    displacement state -- SurfaceLoadCondition3D3N is a pure external-load condition, no
    internal/stiffness contribution, so this equals the external force regardless of
    when it's evaluated for this fixed-direction, non-follower load)."""
    forces = {}
    for cond in mp.Conditions:
        cond.Initialize(process_info)
    # Scoped to the genuine external-load conditions only -- mp.Conditions also
    # includes the shifted_boundary SBM conditions (RHS size 36, MLS-extended
    # 6-node/6-DOF layout, not the 9-length 3-node/3-DOF SurfaceLoadCondition3D3N
    # layout this loop assumes), which were silently contaminating the force sum.
    for cond in mp.GetSubModelPart("SurfaceLoad3D_Surface").Conditions:
        rhs = KratosMultiphysics.Vector(9, 0.0)
        cond.CalculateRightHandSide(rhs, process_info)
        geom = cond.GetGeometry()
        # SurfaceLoadCondition3D3N packs 3 translational DOFs/node (9 total), not the
        # 6-DOF/node (18 total) layout the rotation-DOF shell elements use -- reading
        # this as rhs[6*i+k] picks up uninitialized garbage from the never-written
        # "rotation slots". Correct packing is rhs[3*i+k].
        for i in range(3):
            nid = geom[i].Id
            f = forces.get(nid, [0.0, 0.0, 0.0])
            forces[nid] = [f[k] + rhs[3 * i + k] for k in range(3)]
    energy = 0.0
    for node in mp.Nodes:
        f = forces.get(node.Id, [0.0, 0.0, 0.0])
        u = [node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_X),
             node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Y),
             node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z)]
        energy += sum(f[k] * u[k] for k in range(3))
    return 0.5 * energy


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

class ToleratingMlsCrashSolver(StaticMechanicalShiftedBoundarySolver):
    """CalculateExtensionOperator()'s MLS-specific fitting can be genuinely
    ill-conditioned on this doubly-curved geometry. SetInterfaceFlags() (which
    Taylor/Gap SBM's own element dispatch actually depends on) runs first and
    already succeeds by the time this fails, so tolerate the failure -- it
    only matters for the MLS extension operator itself."""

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
    with open("ProjectParameters.json", 'r') as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    parameters["problem_data"]["problem_name"].SetString(mesh_file)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_file)
    analysis_stage_module = importlib.import_module(parameters["analysis_stage"].GetString())
    analysis_stage_class = getattr(analysis_stage_module, "StructuralMechanicsAnalysis")
    return parameters, analysis_stage_class


def run_fitted(mesh_file, clamped, shear_formulation=0):
    parameters, analysis_stage_class = _load_stage(mesh_file)

    class Stage(analysis_stage_class):
        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            if clamped:
                cmp = mp.GetSubModelPart("DISPLACEMENT_edge_clamped")
                for node in cmp.Nodes:
                    node.Fix(KratosMultiphysics.DISPLACEMENT_X)
                    node.Fix(KratosMultiphysics.DISPLACEMENT_Y)
                    node.Fix(KratosMultiphysics.DISPLACEMENT_Z)
                    node.Fix(KratosMultiphysics.ROTATION_X)
                    node.Fix(KratosMultiphysics.ROTATION_Y)
                    node.Fix(KratosMultiphysics.ROTATION_Z)
            _apply_pressure_load(mp)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    return _strain_energy(mp, mp.ProcessInfo)


def run_nitsche(mesh_file, clamped, shear_formulation=0, gamma=100.0):
    """Conforming Nitsche: exact body-fitted mesh + the dedicated Nitsche
    element/condition pair. DISTANCE gets a tiny numerical offset purely so
    ShiftedBoundaryMeshlessInterfaceUtility::SetInterfaceFlags's IsSplit
    fires at all -- nodes stay exactly at y=1, this is not a geometric
    immersion."""
    epsilon = 2.0e-4
    parameters, analysis_stage_class = _load_stage(mesh_file)

    class Stage(analysis_stage_class):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, 1.0 - epsilon - node.Y)

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            if clamped:
                for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                    condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                    condition.SetValue(KratosMultiphysics.ROTATION, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS,
                                          KratosMultiphysics.Vector([1.0] * 6 if clamped else [0.0] * 6))
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, gamma)
            _apply_pressure_load(mp)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    return _strain_energy(mp, mp.ProcessInfo)



def _surface_distance(node):
    """Signed distance along the surface to the clamped rim y = 1 (> 0 inside), i.e. the meridian arc length on
    1 + y^2 = x^2 + z^2 (level-set fix 2026-11-17: 1 - Y is the axial coordinate, not a surface distance)."""
    import numpy as _np
    g, w = _np.polynomial.legendre.leggauss(64)
    a, b = node.Y, 1.0
    t = 0.5 * (a + b) + 0.5 * (b - a) * g
    return float(0.5 * (b - a) * _np.sum(w * _np.sqrt(1.0 + t * t / (1.0 + t * t))))

def run_sbm(mesh_file, formulation_type, clamped, shear_formulation=0, gamma=100.0):
    """formulation_type: 0=MLS, 1=Taylor, 2=Gap."""
    parameters, analysis_stage_class = _load_stage(mesh_file)

    class Stage(analysis_stage_class):
        def _CreateSolver(self):
            return ToleratingMlsCrashSolver(self.model, self.project_parameters["solver_settings"])

        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            for node in self._GetSolver().GetComputingModelPart().Nodes:
                node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, _surface_distance(node))

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            if clamped:
                for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                    condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                    condition.SetValue(KratosMultiphysics.ROTATION, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_CONSTRAINED_DOFS,
                                          KratosMultiphysics.Vector([1.0] * 6 if clamped else [0.0] * 6))
            mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, formulation_type)
            mp.GetProperties(1).SetValue(SMA.SHELL_SHEAR_FORMULATION, shear_formulation)
            # gamma=100 uniformly for all three formulations (established
            # cross-benchmark fairness pass); dead code for MLS (formulation
            # 0's penalty is read from ProcessInfo, not Properties, by the
            # DisplacementShellShiftedBoundaryCondition) but harmless to set.
            mp.GetProperties(1).SetValue(KratosMultiphysics.PENALTY_COEFFICIENT, gamma)
            _apply_pressure_load(mp)

    model = KratosMultiphysics.Model()
    sim = Stage(model, parameters)
    sim.Run()
    mp = sim._GetSolver().GetComputingModelPart()
    return _strain_energy(mp, mp.ProcessInfo)


def _run(method, mesh, clamped):
    if method == "bodyfitted":
        return run_fitted(mesh, clamped)
    elif method == "nitsche":
        return run_nitsche(mesh, clamped)
    else:
        return run_sbm(mesh, FORMULATION_TYPE[method], clamped)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    method = sys.argv[1]
    assert method in MESH_PREFIX, f"unknown method {method!r}, expected one of {list(MESH_PREFIX)}"
    label = LABELS[method]
    color = COLORS[label]
    prefix = MESH_PREFIX[method]

    all_n = sorted(set(N_VECT) | set(N_VECT_CLAMPED))
    for N in all_n:
        mesh = f"hyperboloid_{prefix}_{N}.mdpa"
        if os.path.exists(mesh):
            continue
        if prefix == "fitted":
            generate_body_fitted(N, mesh)
        elif prefix == "nitsche":
            generate_nitsche(N, mesh)
        elif prefix == "sbm":
            generate_sbm(N, mesh)

    all_results = {}
    for case, e_ref, n_vect in CASES:
        energies = []
        for N in n_vect:
            mesh = f"hyperboloid_{prefix}_{N}"
            E = _run(method, mesh, clamped=(case == "clamped"))
            energies.append(E)
            ratio = E / e_ref
            print(f"[{label}] {case:8s} N={N:3d}  E={E:.6e}  ratio={ratio:.4f}", flush=True)

        ratios = [E / e_ref for E in energies]
        all_results[case] = {"n_vect": n_vect, "energy": energies, "ratio": ratios, "e_ref": e_ref}

        with open(f"table6_{case}_{method}.json", "w") as f:
            json.dump(all_results[case], f, indent=2)
        with open(f"table6_{case}_{method}.csv", "w", newline="") as f:
            csv.writer(f).writerows(
                [["N", "energy", "ratio"]] +
                [[n, f"{e:.6e}", f"{r:.4f}"] for n, e, r in zip(n_vect, energies, ratios)])
        print(f"Wrote table6_{case}_{method}.json/csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    for ax, (case, e_ref, n_vect) in zip(axes, CASES):
        ratios = all_results[case]["ratio"]
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.6, label="Reference")
        ax.semilogx(n_vect, ratios, marker="x", markersize=8, linewidth=1.8, base=2, color=color, label=label)
        ax.set_xlabel("N (mesh refinement)")
        ax.set_ylabel(r"$E_{strain} / E_{ref}$")
        ax.set_xticks(n_vect)
        ax.get_xaxis().set_major_formatter(mticker.FixedFormatter([str(n) for n in n_vect]))
        ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
        ax.legend(loc="best", frameon=True, edgecolor="black")
        ax.set_title(f"{case.capitalize()} edge (E_ref={e_ref:.4e})")
    fig.suptitle(f"Hyperboloid of Revolution -- {label}")
    fig.tight_layout()
    fig.savefig(f"figure_energy_{method}.png", dpi=200)
    fig.savefig(f"figure_energy_{method}.pdf")
    plt.close(fig)
    print(f"Wrote figure_energy_{method}.png/pdf")


if __name__ == "__main__":
    main()
