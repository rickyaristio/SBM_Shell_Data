#!/bin/bash
# 5.4 Conditioning and penalty sensitivity: boundary position (levels 2-4, t = 1; level 4, t = 0.001), mesh size
# (flat cantilever, clamped circle), penalty constant 1-1000 (flat plates, circle, roof), unstabilized cut elements.
# The flat-plate studies run in flat_copy/<case>/aligned_mesh/<method>/, whose StructuralMaterials.json they share,
# so each method folder is one sequential chain.
cd "$(dirname "$0")"; source ../launch_common.sh
G="1 3 10 30 100 1000"; O="$PWD/results/q3_flat"
pen() { for c in cantilever simply_supported; do for g in $G; do
  printf 'RERUN61_GAMMA=%s RERUN61_OUT=%s/g%s python3 flat_copy/run_flat_plate.py %s %s dsg 1; ' $g "$O" $g $c $1; done; done; }
run_jobs ${JOBS:-4} <<EOF2
$(for m in mls taylor gap; do j=""
  for L in 2 3 4; do j+="python3 run_condition_boundary_position.py $m $L; "; done
  j+="COND_T=0.001 python3 run_condition_boundary_position.py $m 4; "
  [ $m = gap ] && j+="SBM_GAP_JUMP=1 python3 run_condition_boundary_position.py gap 4; SBM_GAP_JUMP=1 COND_T=0.001 python3 run_condition_boundary_position.py gap 4; "
  j+="python3 run_condition_mesh_size.py flat $m; $(pen $m)"
  echo "flat_$m | $j"; done)
flat_strong | python3 run_condition_mesh_size.py flat strong; COND_T=0.001 python3 run_condition_mesh_size.py flat strong
flat_weak | python3 run_condition_mesh_size.py flat weak; WEAK_GAMMA=10 python3 run_condition_mesh_size.py flat weak10
$(for m in mls taylor gap strong; do echo "circle_mesh_size_$m | python3 run_condition_mesh_size.py circle $m"; done)
circle_mesh_size_gap_jump | SBM_GAP_JUMP=1 python3 run_condition_mesh_size.py circle gap
$(for bc in clamped ss; do for m in mls taylor gap; do echo "circle_penalty_${m}_$bc | python3 run_penalty_circle.py $m $bc"; done
  echo "circle_penalty_gap_jump_$bc | SBM_GAP_JUMP=1 python3 run_penalty_circle.py gap $bc"; done)
cut_elements | python3 run_cut_element_nitsche.py nitsche 10
EOF2
# penalty sweep on the Scordelis-Lo roof (runs in 5_3_1_scordelis_lo_roof/sbm_<method>: not together with 5.3)
S="IC_MODE=sbm IC_SOLVE_RULE=gauss IC_NMAX=16 IC_REF_FILE=lb_ref_t0.25_scordelis_fitted_5.npz"
P=5_4_conditioning_penalty/roof_penalty_sweep/run_roof_penalty_sweep.py
run_jobs 2 <<EOF2
roof_taylor | cd .. && $(for a in 1 10 100 1000; do printf '%s IC_METHOD=taylor IC_TAG=as_taylor_gauss_a%s RERUN_GAMMA=%s RERUN_PROP_GAMMA=%s python3 %s; ' "$S" $a $a $a $P; done)
roof_gap | cd .. && $(for a in 1 10 100 1000; do printf '%s IC_METHOD=gap IC_TAG=as_gap_gauss_a%s RERUN_GAMMA=%s RERUN_PROP_GAMMA=%s python3 %s; ' "$S" $a $a $a $P; done; for a in 1 10 100 1000; do printf 'SBM_GAP_JUMP=1 %s IC_METHOD=gap IC_TAG=as_gapjump_gauss_a%s RERUN_GAMMA=%s RERUN_PROP_GAMMA=%s python3 %s; ' "$S" $a $a $a $P; done)
EOF2
