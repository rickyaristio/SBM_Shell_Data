"""Q3: sensitivity of the L2 error to the penalty coefficient, immersed circular plate t = 0.1, levels 3 and 4.
Usage: python3 run_penalty_circle.py <mls|taylor|gap> <clamped|ss>  ->  results/q3_circle_<method>_<bc>.json"""
import json
import math
import os
import sys

import KratosMultiphysics as KM  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "5_2_1_circular_plate"))
import circular_plate_setup as cc  # noqa: E402
import run_circular_plate as rc  # noqa: E402

GAMMAS = [1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]


def main():
    method, bc = sys.argv[1], sys.argv[2]
    jsuf = "_jump" if os.environ.get("SBM_GAP_JUMP") else ""   # full Gap-SBM (2026-12-11, review)
    if jsuf:
        rc.install_gap_jumps()
    out = []
    mat = os.path.join(HERE, "results", f"mat_q3_{method}_{bc}_{os.getpid()}.json")
    for g in GAMMAS:
        rc.GAMMA = g
        rc.write_materials(mat, 0.1)
        errs = []
        for lvl in (3, 4):
            try:
                errs.append(rc.run_level(method, bc, 0.1, lvl, mat)[0])
            except Exception as exc:
                errs.append(None)
                print("FAILED", g, lvl, str(exc)[:200], flush=True)
        rate = math.log2(errs[0] / errs[1]) if all(errs) else None
        out.append({"gamma": g, "err_l3": errs[0], "err_l4": errs[1], "rate": rate})
        print("Q3", method, bc, out[-1], flush=True)
        with open(os.path.join(HERE, "results", f"q3_circle_{method}_{bc}{jsuf}.json"), "w") as f:
            json.dump(out, f, indent=1)
    os.remove(mat)


if __name__ == "__main__":
    main()
