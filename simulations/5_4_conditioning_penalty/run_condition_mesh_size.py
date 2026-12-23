"""Q2: how does the condition number grow with h?  gamma = 10, DSG, t = 1 (flat cantilever) or t = 0.1 (clamped circle).
Usage: python3 run_condition_mesh_size.py flat <mls|taylor|gap|strong|weak|weak10>   or   python3 run_condition_mesh_size.py circle <mls|taylor|gap|strong>
Results: results/q2_<case>_<method>.json"""
import json
import os
import sys

import KratosMultiphysics as KM
import KratosMultiphysics.ConvectionDiffusionApplication  # noqa: F401
import KratosMultiphysics.LinearSolversApplication  # noqa: F401

import condition_number_hook as sc

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_LEVEL = 4
JSUF = "_jump" if os.environ.get("SBM_GAP_JUMP") else ""   # full Gap-SBM (2026-12-11, review)


def save(case, method, out):
    with open(os.path.join(HERE, "results", f"q2_{case}_{method}{sc.TSUF}{JSUF}.json"), "w") as f:
        json.dump(out, f, indent=1)


def flat(method):
    d = {"strong": "bodyfitted", "weak": "nitsche", "weak10": "nitsche"}.get(method, "sbm_" + method)
    os.chdir(os.path.join(HERE, "flat_copy", "cantilever", "aligned_mesh", d))
    sys.path.insert(0, ".")
    import run_all as drv
    drv.H_VECT = drv.H_VECT[:MAX_LEVEL + 1]
    pen = 10.0 if method == "weak10" else None
    if pen is not None:
        m = json.load(open("StructuralMaterials.json"))
        m["properties"][0]["Material"]["Variables"]["PENALTY_COEFFICIENT"] = pen
        json.dump(m, open("StructuralMaterials.json", "w"), indent=2)
    res = {"strong": lambda: drv.run_body_fitted(1.0), "weak": lambda: drv.run_nitsche(1.0), "weak10": lambda: drv.run_nitsche(1.0)}
    errs, _ = res[method]() if method in res else drv.run_sbm(1.0, {"mls": 0, "taylor": 1, "gap": 2}[method])
    out = [dict(r, h=h, err=e) for r, h, e in zip(sc.RECORDS, drv.H_VECT, errs)]
    print("Q2 flat", method, out, flush=True)
    save("flat", method, out)


def circle(method):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "5_2_1_circular_plate"))
    import run_circular_plate as rc
    import circular_plate_setup as cc
    m = "bodyfitted" if method == "strong" else method
    mat = os.path.join(HERE, "results", f"mat_q2_{method}_{os.getpid()}.json")
    rc.write_materials(mat, 0.1)
    if JSUF:
        rc.install_gap_jumps()
    out = []
    for lvl in range(MAX_LEVEL + 1):
        sc.RECORDS.clear()
        err, _, _ = rc.run_level(m, "clamped", 0.1, lvl, mat)
        h = 2.0 * cc.A_BOX / (8 * 2 ** lvl) if m != "bodyfitted" else cc.R / (4 * 2 ** lvl)
        out.append(dict(sc.RECORDS[-1], h=h, err=err))
        print("Q2 circle", method, lvl, out[-1], flush=True)
        save("circle", method, out)
    os.remove(mat)


if __name__ == "__main__":
    sc.install()
    {"flat": flat, "circle": circle}[sys.argv[1]](sys.argv[2])
