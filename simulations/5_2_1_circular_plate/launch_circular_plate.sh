#!/bin/bash
# 5.2.1 Immersed circular plate, t = 0.1: convergence (levels 0-5, fields captured for the boundary errors and the
# rotation/moment table), full Gap-SBM, simply supported level 6, unstructured background meshes.
cd "$(dirname "$0")"; source ../launch_common.sh
C="CIRCLE_CAPTURE=1"
run_jobs ${JOBS:-4} <<EOF2
$(for bc in clamped ss; do for m in bodyfitted mls taylor; do echo "${m}_$bc | $C python3 run_circular_plate.py $m $bc 0.1 5"; done
  echo "gap_$bc | $C CIRCLE_TAG=_nodal python3 run_circular_plate.py gap $bc 0.1 5"
  echo "gap_jump_$bc | $C SBM_GAP_JUMP=1 CIRCLE_TAG=_nodal_jump python3 run_circular_plate.py gap $bc 0.1 5"; done)
EOF2
# unstructured background meshes (writes unstructured_meshes/circle_sbm_<l>.mdpa), then the SBM runs on them
[ -n "$DRY_RUN" ] || python3 unstructured_meshes/make_unstructured_meshes.py 0 1 2 3 4 5 > logs/make_unstructured_meshes.log 2>&1
U="CIRCLE_MESH_DIR=$PWD/unstructured_meshes"
run_jobs ${JOBS:-4} <<EOF2
$(for bc in clamped ss; do for m in mls taylor; do echo "${m}_${bc}_unstr | $U CIRCLE_TAG=_unstr python3 run_circular_plate.py $m $bc 0.1 5"; done
  echo "gap_${bc}_unstr | $U CIRCLE_TAG=_nodal_unstr python3 run_circular_plate.py gap $bc 0.1 5"
  echo "gap_jump_${bc}_unstr | $U SBM_GAP_JUMP=1 CIRCLE_TAG=_nodal_jump_unstr python3 run_circular_plate.py gap $bc 0.1 5"; done)
EOF2
# level 6 (about 30 GB each)
run_jobs ${JOBS_HEAVY:-2} <<EOF2
taylor_ss_L6 | python3 run_circular_plate.py taylor ss 0.1 6:6
gap_ss_L6 | CIRCLE_TAG=_nodal python3 run_circular_plate.py gap ss 0.1 6:6
gap_jump_ss_L6 | SBM_GAP_JUMP=1 CIRCLE_TAG=_nodal_jump python3 run_circular_plate.py gap ss 0.1 6:6
EOF2
