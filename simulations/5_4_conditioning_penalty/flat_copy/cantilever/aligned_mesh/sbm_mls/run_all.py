"""
Cantilever plate: BodyFitted, NitscheConforming, SBM MLS/Taylor/Gap, at a given
thickness t. Run from within each method's own directory (mesh files differ per
dir). Uses cantilever_l2.py (copied into each dir) for a consistent L2 metric
across all five methods. Returns both L2 error and tip (max-X node) displacement
at each mesh level; failures at a given level (e.g. extreme thinness) are caught
so one bad level doesn't lose the rest of the sweep.
"""
import sys
import json
import importlib
import KratosMultiphysics
import KratosMultiphysics.ConvectionDiffusionApplication
import KratosMultiphysics.StructuralMechanicsApplication as SMA
sys.path.insert(0, ".")
from cantilever_l2 import compute_l2

H_VECT = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]


def set_thickness(t):
    """Write THICKNESS directly into StructuralMaterials.json -- proven reliable
    (used manually earlier this session) unlike a Properties-level runtime override,
    which risks being too late relative to constitutive-law initialization."""
    with open("StructuralMaterials.json") as f:
        d = json.load(f)
    d["properties"][0]["Material"]["Variables"]["THICKNESS"] = t
    with open("StructuralMaterials.json", 'w') as f:
        json.dump(d, f, indent=2)


def _load_stage(mesh_name):
    with open("ProjectParameters.json", 'r') as f:
        parameters = KratosMultiphysics.Parameters(f.read())
    analysis_stage_module_name = parameters["analysis_stage"].GetString()
    analysis_stage_class_name = analysis_stage_module_name.split('.')[-1]
    analysis_stage_class_name = ''.join(x.title() for x in analysis_stage_class_name.split('_'))
    analysis_stage_module = importlib.import_module(analysis_stage_module_name)
    analysis_stage_class = getattr(analysis_stage_module, analysis_stage_class_name)
    parameters["problem_data"]["problem_name"].SetString(mesh_name)
    parameters["solver_settings"]["model_import_settings"]["input_filename"].SetString(mesh_name)
    parameters["output_processes"]["gid_output"][0]["Parameters"]["output_name"].SetString(mesh_name)
    return parameters, analysis_stage_class


def _tip_disp(mp):
    max_x0 = -1.0e16
    node = None
    for n in mp.Nodes:
        if n.X0 > max_x0:
            max_x0 = n.X0
            node = n
    return node.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT_Z)


def run_body_fitted(t):
    set_thickness(t)
    errs, disps = [], []
    for i_mesh in range(len(H_VECT)):
        try:
            parameters, cls = _load_stage(f"cook_membrane_fitted_ref_{i_mesh}")
            model = KratosMultiphysics.Model()
            sim = cls(model, parameters)
            sim.Run()
            mp = sim._GetSolver().GetComputingModelPart()
            errs.append(compute_l2(mp, t, check_active=False))
            disps.append(_tip_disp(mp))
        except Exception as exc:
            print(f"[run_body_fitted] level {i_mesh} FAILED: {exc}", flush=True)
            errs.append(None)
            disps.append(None)
    return errs, disps


def run_nitsche(t):
    set_thickness(t)
    errs, disps = [], []
    for i_mesh in range(len(H_VECT)):
        try:
            parameters, cls = _load_stage(f"cook_membrane_fitted_ref_{i_mesh}")
            level_set_x_position = 0.001

            class Stage(cls):
                def ModifyInitialGeometry(self):
                    super().ModifyInitialGeometry()
                    for node in self._GetSolver().GetComputingModelPart().Nodes:
                        node.SetSolutionStepValue(KratosMultiphysics.DISTANCE, 0, node.X - level_set_x_position)

                def ApplyBoundaryConditions(self):
                    super().ApplyBoundaryConditions()
                    mp = self._GetSolver().GetComputingModelPart()
                    mp.ProcessInfo[KratosMultiphysics.PENALTY_COEFFICIENT] = 0.0
                    for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                        condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])

            model = KratosMultiphysics.Model()
            sim = Stage(model, parameters)
            sim.Run()
            mp = sim._GetSolver().GetComputingModelPart()
            errs.append(compute_l2(mp, t, check_active=False))
            disps.append(_tip_disp(mp))
        except Exception as exc:
            print(f"[run_nitsche] level {i_mesh} FAILED: {exc}", flush=True)
            errs.append(None)
            disps.append(None)
    return errs, disps


def run_sbm(t, formulation_type):
    set_thickness(t)
    errs, disps = [], []
    for i_mesh in range(len(H_VECT)):
        try:
            # Confirmed needed for MLS too: reverting to "_ref_" (sawtooth) mesh
            # brought back oscillating rates (1.4, 2.013, 2.68, 1.035, 2.514, 0.821),
            # so the aligned mesh stays -- the remaining MLS gap is not the mesh.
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
                    penalty_factor = 100.0 if formulation_type == 0 else 0.0
                    mp.ProcessInfo[KratosMultiphysics.PENALTY_COEFFICIENT] = penalty_factor
                    for condition in mp.GetSubModelPart("shifted_boundary").Conditions:
                        condition.SetValue(KratosMultiphysics.DISPLACEMENT, [0.0, 0.0, 0.0])
                    mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, formulation_type)

            model = KratosMultiphysics.Model()
            sim = Stage(model, parameters)
            sim.Run()
            mp = sim._GetSolver().GetComputingModelPart()
            errs.append(compute_l2(mp, t, check_active=False))
            disps.append(_tip_disp(mp))
        except Exception as exc:
            print(f"[run_sbm f={formulation_type}] level {i_mesh} FAILED: {exc}", flush=True)
            errs.append(None)
            disps.append(None)
    return errs, disps
