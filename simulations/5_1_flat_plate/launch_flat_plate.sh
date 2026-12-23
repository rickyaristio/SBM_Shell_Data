#!/bin/bash
# 5.1 Flat plate: L2 errors for t = 1, 0.1, 0.01, 0.001 with DSG shear (all methods) and displacement-based shear
# (cantilever, SBM), H1 errors at t = 1, full Gap-SBM, and DSG without the Stenberg factor (5.1.3, t = 0.001).
# Runs in one case folder share its StructuralMaterials.json, so each case is one sequential chain (2 jobs).
cd "$(dirname "$0")"; source ../launch_common.sh
T="1 0.1 0.01 0.001"; O="$PWD"
for c in cantilever simply_supported; do
    j=""
    for m in bodyfitted nitsche mls taylor gap; do j+="RERUN61_OUT=$O/results/l2 python3 run_flat_plate.py $c $m dsg $T; "; done
    [ $c = cantilever ] && for m in mls taylor gap; do j+="RERUN61_OUT=$O/results/l2 python3 run_flat_plate.py $c $m naive $T; "; done
    j+="SBM_GAP_JUMP=1 RERUN61_OUT=$O/results/l2_gap_jump python3 run_flat_plate.py $c gap dsg $T; "
    [ $c = cantilever ] && j+="SBM_GAP_JUMP=1 RERUN61_OUT=$O/results/l2_gap_jump python3 run_flat_plate.py $c gap naive $T; "
    for m in bodyfitted nitsche mls taylor gap; do j+="H1_61_OUT=$O/results/h1 python3 run_flat_plate_h1.py $c $m 1; "; done
    j+="SBM_GAP_JUMP=1 H1_61_OUT=$O/results/h1_gap_jump python3 run_flat_plate_h1.py $c gap 1; "
    for m in bodyfitted mls taylor gap; do j+="SHELL_STENBERG_ALPHA=0 RERUN61_OUT=$O/results/l2_alpha0 python3 run_flat_plate.py $c $m dsg 0.001; "; done
    echo "$c | $j"
done | run_jobs 2
