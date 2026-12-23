"""
Simply-supported plate (half-span + symmetry): BodyFitted, NitscheConforming, SBM
MLS/Taylor/Gap, at thickness t (Section 5.1, t = 1). Run
from within each method's own directory (mesh files differ per dir). Uses
simply_supported_l2.py's compute_l2_ss for a consistent L2 metric across all five
methods.

check_active convention (confirmed, not optional): SBM methods (run_sbm) use
check_active=True, excluding inactive/ghost elements from the L2 sum -- their
extrapolated extension-region values don't shrink under refinement, so leaving
them in silently floors the measured rate. This boundary condition (a free
rotational DOF at the immersed edge, unlike the fully-clamped cantilever) makes
that pollution large enough to matter: it flattened Gap SBM's true rate-2 down to
an apparent rate~1.5, and hit Gap harder than Taylor/MLS precisely because Gap's
true error shrinks fastest. Body-fitted/Nitsche use check_active=False (body-fitted
has no ACTIVE-flag concept at all; Nitsche kept in the same convention for parity).
"""
import sys
import json
import importlib
import KratosMultiphysics
import KratosMultiphysics.StructuralMechanicsApplication as SMA
sys.path.insert(0, ".")
from simply_supported_l2 import compute_l2_ss

H_VECT = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]
GAMMA = 10.0


def set_thickness_and_gamma(t, gamma=None):
    if gamma is None:                      # read GAMMA at call time, so that drivers can override it (2026-12-04)
        gamma = GAMMA
    with open("StructuralMaterials.json") as f:
        d = json.load(f)
    d["properties"][0]["Material"]["Variables"]["THICKNESS"] = t
    d["properties"][0]["Material"]["Variables"]["PENALTY_COEFFICIENT"] = gamma
    with open("StructuralMaterials.json", 'w') as f:
        json.dump(d, f, indent=2)


def _load_stage(mesh_name):
    with open("ProjectParameters.json", 'r') as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    analysis_stage_module_name = parameters["analysis_stage"].GetString()
    analysis_stage_class_name = ''.join(x.title() for x in analysis_stage_module_name.split('.')[-1].split('_'))
    analysis_stage_module = importlib.import_module(analysis_stage_module_name)
    analysis_stage_class = getattr(analysis_stage_module, analysis_stage_class_name)
    parameters["problem_data"]["problem_name"].SetString(mesh_name)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_name)
    return parameters, analysis_stage_class


def _midspan_disp(mp):
    node = max(mp.Nodes, key=lambda n: n.X0)
    return node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z)


def run_body_fitted(t):
    set_thickness_and_gamma(t)
    errs, disps = [], []
    for i_mesh in range(len(H_VECT)):
        parameters, cls = _load_stage(f"cook_membrane_fitted_ref_{i_mesh}")
        model = KratosMultiphysics.Model()
        sim = cls(model, parameters)
        sim.Run()
        mp = sim._GetSolver().GetComputingModelPart()
        errs.append(compute_l2_ss(mp, t=t, check_active=False))
        disps.append(_midspan_disp(mp))
    return errs, disps


def run_nitsche(t):
    set_thickness_and_gamma(t)
    errs, disps = [], []
    for i_mesh in range(len(H_VECT)):
        parameters, cls = _load_stage(f"cook_membrane_fitted_ref_{i_mesh}")
        level_set_x_position = 0.001  # avoid overlap with the conforming boundary

        class Stage(cls):
            def ModifyInitialGeometry(self):
                super().ModifyInitialGeometry()
                for node in self._GetSolver().GetComputingModelPart().Nodes:
                    node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, node.X - level_set_x_position)

            def ApplyBoundaryConditions(self):
                super().ApplyBoundaryConditions()
                mp = self._GetSolver().GetComputingModelPart()
                mp.GetProperties(1).SetValue(
                    SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0, 1.0, 1.0, 1.0, 0.0, 1.0]))

        model = KratosMultiphysics.Model()
        sim = Stage(model, parameters)
        sim.Run()
        mp = sim._GetSolver().GetComputingModelPart()
        errs.append(compute_l2_ss(mp, t=t, check_active=False))
        disps.append(_midspan_disp(mp))
    return errs, disps


def run_sbm(t, formulation_type):
    set_thickness_and_gamma(t)
    errs, disps = [], []
    for i_mesh in range(len(H_VECT)):
        # Constant-d/h=0.5 aligned mesh, same fix as the cantilever (Table 1) benchmark.
        parameters, cls = _load_stage(f"cook_membrane_sbm_aligned_{i_mesh}")
        level_set_x_position = 0.0

        class Stage(cls):
            def ModifyInitialGeometry(self):
                super().ModifyInitialGeometry()
                for node in self._GetSolver().GetComputingModelPart().Nodes:
                    node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, node.X - level_set_x_position)

            def ApplyBoundaryConditions(self):
                super().ApplyBoundaryConditions()
                mp = self._GetSolver().GetComputingModelPart()
                for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                    condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, formulation_type)
                mp.GetProperties(1).SetValue(
                    SMA.SBM_CONSTRAINED_DOFS, KratosMultiphysics.Vector([1.0, 1.0, 1.0, 1.0, 0.0, 1.0]))

        model = KratosMultiphysics.Model()
        sim = Stage(model, parameters)
        sim.Run()
        mp = sim._GetSolver().GetComputingModelPart()
        errs.append(compute_l2_ss(mp, t=t, check_active=True))
        disps.append(_midspan_disp(mp))
    return errs, disps
