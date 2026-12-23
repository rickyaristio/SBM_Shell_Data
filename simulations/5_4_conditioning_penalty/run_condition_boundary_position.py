"""Q1: does the condition number stay bounded as the true boundary moves across an element?
Cantilever plate t = 1, gamma = 10, DSG; true boundary at d/h from the surrogate line.
Usage: python3 run_condition_boundary_position.py <mls|taylor|gap> <level>   ->  results/q1_<method>_L<level>.json"""
import importlib
import json
import os
import sys

import KratosMultiphysics as KM
import KratosMultiphysics.ConvectionDiffusionApplication  # noqa: F401
import KratosMultiphysics.LinearSolversApplication  # noqa: F401
import KratosMultiphysics.StructuralMechanicsApplication as SMA

import condition_number_hook as sc

HERE = os.path.dirname(os.path.abspath(__file__))
FTYPE = {"mls": 0, "taylor": 1, "gap": 2}
RATIOS = [0.999, 0.9, 0.75, 0.5, 0.25, 0.1, 0.01, 0.001]
# 2026-12-09 (review): Q1_RATIOS="1e-4,1e-6,..." and Q1_TAG for the d/h -> 0 study of SBM-MLS
if os.environ.get("Q1_RATIOS"):
    RATIOS = [float(v) for v in os.environ["Q1_RATIOS"].split(",")]
Q1_TAG = os.environ.get("Q1_TAG", "") + ("_jump" if os.environ.get("SBM_GAP_JUMP") else "")


def run(method, level, ratio):
    with open("ProjectParameters.json") as f:
        par = KM.Parameters(f.read())
    name = f"cook_membrane_sbm_aligned_{level}"
    par["problem_data"]["problem_name"].SetString(name)
    par["solver_settings"]["model_import_settings"]["input_filename"].SetString(name)
    par.RemoveValue("output_processes")
    module = par["analysis_stage"].GetString()
    cls = getattr(importlib.import_module(module), "".join(x.title() for x in module.split(".")[-1].split("_")))

    class Stage(cls):
        def ModifyInitialGeometry(self):
            super().ModifyInitialGeometry()
            nodes = self._GetSolver().GetComputingModelPart().Nodes
            xs = sorted({round(n.X, 10) for n in nodes})
            h = xs[1] - xs[0]
            self.x_b = xs[1] - ratio * h                      # surrogate = first node column inside, distance d = ratio * h
            for n in nodes:
                n.SetSolutionStepValue(KM.DISTANCE, 0, n.X - self.x_b)
                n.SetValue(KM.NORMAL, [-1.0, 0.0, 0.0])         # closest-point direction -grad(phi) (iGap, 2026-12-04)

        def InitializeSolutionStep(self):
            if os.environ.get("SBM_GAP_JUMP"):         # full Gap-SBM: Collins' jump terms (2026-12-11, review)
                mp = self._GetSolver().GetComputingModelPart()
                if not mp.HasSubModelPart("GapJumps"):
                    SMA.CreateSbmGapJumpConditions(mp, mp.CreateSubModelPart("GapJumps"))
            super().InitializeSolutionStep()

        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            mp.ProcessInfo[KM.PENALTY_COEFFICIENT] = 100.0 if FTYPE[method] == 0 else 0.0
            for c in mp.GetSubModelPart("shifted_boundary").Conditions:
                c.SetValue(KM.DISPLACEMENT, [0.0, 0.0, 0.0])
            mp.GetProperties(1).SetValue(SMA.SBM_FORMULATION_TYPE, FTYPE[method])

    sim = Stage(KM.Model(), par)
    sim.Run()
    return max(abs(n.GetSolutionStepValue(KM.DISPLACEMENT_Z)) for n in sim._GetSolver().GetComputingModelPart().Nodes)


def main():
    method, level = sys.argv[1], int(sys.argv[2])
    sc.install()
    os.chdir(os.path.join(HERE, "flat_copy", "cantilever", "aligned_mesh", "sbm_" + method))
    out = []
    for ratio in RATIOS:
        sc.RECORDS.clear()
        try:
            wmax = run(method, level, ratio)
            rec = dict(sc.RECORDS[-1])
            rec["w_max"] = wmax
        except Exception as exc:
            rec = {"error": str(exc)[:200]}
        rec["d_over_h"] = ratio
        out.append(rec)
        print("Q1", method, "L", level, rec, flush=True)
    with open(os.path.join(HERE, "results", f"q1_{method}_L{level}{sc.TSUF}{Q1_TAG}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
