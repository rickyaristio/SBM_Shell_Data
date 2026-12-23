#!/bin/bash
# 5.2.2 Immersed cylindrical patch: t = 0.05 (levels 0-5; Strong conforming 0-6, level 6 = reference), thin
# patch t = 0.001 against the level-7 reference, Strong conforming on the snapped SBM mesh.
cd "$(dirname "$0")"; source ../launch_common.sh
run_jobs ${JOBS:-4} <<EOF2
$(for bc in clamped ss0; do echo "bodyfitted_$bc | python3 run_cylindrical_patch.py bodyfitted $bc 6"
  for m in mls taylor gap; do echo "${m}_$bc | python3 run_cylindrical_patch.py $m $bc 5"; done
  echo "gap_jump_$bc | SBM_GAP_JUMP=1 PATCH_TAG=_jump python3 run_cylindrical_patch.py gap $bc 5"; done)
EOF2
# thin patch, t = 0.001: levels 0-3 (tag _lo) and 4-6 (about 28 GB each)
TH="PATCH_T=0.001 PATCH_REF_LEVEL=7"
run_jobs ${JOBS:-4} <<EOF2
$(for bc in clamped ss0; do for m in bodyfitted mls taylor gap; do echo "thin_${m}_${bc}_lo | $TH PATCH_TAG=_lo python3 run_cylindrical_patch.py $m $bc 0:3"; done
  echo "thin_snapped_$bc | $TH python3 run_strong_snapped_mesh.py $bc 0,1,2,3,4,5,6"; done)
EOF2
run_jobs ${JOBS_HEAVY:-2} <<EOF2
$(for bc in clamped ss0; do for m in bodyfitted mls taylor gap; do echo "thin_${m}_$bc | $TH python3 run_cylindrical_patch.py $m $bc 4:6"; done
  echo "thin_gap_jump_$bc | $TH SBM_GAP_JUMP=1 PATCH_TAG=_jump python3 run_cylindrical_patch.py gap $bc 0:6"; done)
EOF2
# references (included in results/): t = 0.05 from the bodyfitted runs above (level 6);
# thin: PATCH_T=0.001 PATCH_REF_LEVEL=7 python3 run_cylindrical_patch.py bodyfitted <bc> 7:7
