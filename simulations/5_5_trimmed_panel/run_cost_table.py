"""Wall-clock cost of one solve (mesh import, assembly incl. MLS/SBM set-up, direct solve), clamped panel, one thread.
Writes results/cost_table.json; run sequentially so that timings are not affected by other processes."""
import json
import os
import sys
import time

import KratosMultiphysics as KM

import run_trimmed_panel as rs
import trimmed_panel_setup as sc

_orig = rs.StructuralMechanicsAnalysis.InitializeSolutionStep


def _init_step(self):           # 2026-12-11: full Gap-SBM ("gapjump"): jump conditions as rs.install_gap_jumps, only if SBM_GAP_JUMP is set
    mp = self._GetSolver().GetComputingModelPart()
    if os.environ.get("SBM_GAP_JUMP") and not mp.HasSubModelPart("GapJumps"):
        rs.SMA.CreateSbmGapJumpConditions(mp, mp.CreateSubModelPart("GapJumps"))
    _orig(self)


rs.StructuralMechanicsAnalysis.InitializeSolutionStep = _init_step
out = []
mat = os.path.join(sc.HERE, "results", f"mat_cost_{os.getpid()}.json")
rs.write_materials(mat)
for level in (3, 4, 5):
    for method in ("bodyfitted", "taylor", "mls", "gap", "gapjump"):
        if method in ("gap", "gapjump"):
            os.environ["SBM_NODAL_SHIFT"] = "1"
        if method == "gapjump":
            os.environ["SBM_GAP_JUMP"] = "1"
        else:
            os.environ.pop("SBM_GAP_JUMP", None)
        t0 = time.perf_counter()
        mp = rs.solve("gap" if method == "gapjump" else method, "clamped", level, mat)
        t = time.perf_counter() - t0
        nodes = {n.Id for e in mp.Elements if method == "bodyfitted" or e.Is(KM.ACTIVE) for n in e.GetGeometry()}
        rec = {"level": level, "method": method, "dofs": 6 * len(nodes), "seconds": t}
        out.append(rec)
        print("COST", rec, flush=True)
        json.dump(out, open(os.path.join(sc.HERE, "results", "cost_table.json"), "w"), indent=1)
os.remove(mat)
