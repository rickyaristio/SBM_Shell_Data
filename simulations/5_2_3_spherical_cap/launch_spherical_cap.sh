#!/bin/bash
# 5.2.3 Immersed spherical cap, levels 0-5, clamped and simply supported, all methods and full Gap-SBM.
cd "$(dirname "$0")"; source ../launch_common.sh
run_jobs ${JOBS:-4} <<EOF2
$(for bc in clamped ss0; do for m in bodyfitted mls taylor gap; do echo "${m}_$bc | python3 run_spherical_cap.py $m $bc 0:5"; done
  echo "gap_jump_$bc | SBM_GAP_JUMP=1 SHOWCASE_TAG=_jump python3 run_spherical_cap.py gap $bc 0:5"; done)
EOF2
