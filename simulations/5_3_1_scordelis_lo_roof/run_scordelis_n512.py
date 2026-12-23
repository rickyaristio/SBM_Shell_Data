"""
Scordelis-Lo roof, one extra L2 level (N = 512), gamma = 10, against the N = 1024 Strong conforming reference
(bodyfitted/l2_reference.npz). For the 'stall' study (2026-10-02; rerun 2026-11-17 with the current code, local-frame penalty default): does Gap-SBM keep its rate beyond N = 256,
with and without the jump terms? Strong conforming at N = 512 against the same reference is the reference floor:
errors at or below it are not resolved by this reference.

Usage: python3 scordelis_l2_512.py <bodyfitted|nitsche|mls|taylor|gap> [--jump]
Writes l2_512_2026-11-17/<method>[_jump].json; the paper data in the method folders is not touched.
"""
import functools
import inspect
import json
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
SUBDIR = {"bodyfitted": "bodyfitted", "nitsche": "nitsche", "mls": "sbm_mls", "taylor": "sbm_taylor", "gap": "sbm_gap"}
GAMMA = 10.0


def main():
    method = sys.argv[1]
    jump = "--jump" in sys.argv
    out_dir = os.path.join(HERE, "l2_512_2026-11-17")
    os.makedirs(out_dir, exist_ok=True)
    if jump:
        sys.path.insert(0, os.path.join(HERE, "..", "5_1_flat_plate"))
        import run_flat_plate
        run_flat_plate.install_gap_jump_conditions()

    if method == "gap":                                # iGap: Collins nodal construction needs nodal NORMAL (2026-12-04)
        sys.path.insert(0, "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations")
        import igap_nodal_normals
        igap_nodal_normals.install()
    os.chdir(os.path.join(HERE, SUBDIR[method]))
    sys.path.insert(0, ".")
    import run_all as ra
    for name in ("run_sbm", "run_nitsche"):
        f = getattr(ra, name, None)
        if f is not None and "gamma" in inspect.signature(f).parameters:
            setattr(ra, name, functools.partial(f, gamma=GAMMA))

    mp = ra._run(method, f"{ra.MESH_PREFIX[method]}{ra.N_VECT.index(512)}")
    filter_active = method not in ("bodyfitted", "nitsche")
    elem_x, elem_y, elem_uz = ra._extract_active_element_field(mp, filter_active)
    ref = np.load(os.path.join(HERE, "bodyfitted", "l2_reference.npz"))
    ref_interp = LinearNDInterpolator(list(zip(ref["x"], ref["y"])), ref["uz"])
    l2, n_skipped = ra._compute_l2_error(elem_x, elem_y, elem_uz, ref_interp)
    w_a = ra._point_a_deflection(mp)
    print(f"[{method}{' +jump' if jump else ''}] N=512 L2={l2:.6e} (skipped {n_skipped}) w_A={w_a:.6f}", flush=True)
    with open(os.path.join(out_dir, f"{method}{'_jump' if jump else ''}.json"), "w") as fh:
        json.dump({"method": method, "jump": jump, "gamma": GAMMA, "N": 512, "l2": l2, "w_A": w_a,
                   "reference": "Strong conforming N=1024"}, fh, indent=2)


if __name__ == "__main__":
    main()
