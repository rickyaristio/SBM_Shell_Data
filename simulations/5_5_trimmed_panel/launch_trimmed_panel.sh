#!/bin/bash
# 5.5 Trimmed cylindrical panel with cutouts, t = 0.05, levels 1-5: clamped, simply supported and clamped with free
# cutouts (clampfree), all methods and full Gap-SBM; thickness variants t = 0.2 and t = 0.05 against the level-5
# reference (levels 1-4); then the cost table, alone, so that its timings are not disturbed.
cd "$(dirname "$0")"; source ../launch_common.sh
run_jobs ${JOBS:-4} <<EOF2
$(for bc in clamped ss0 clampfree; do for m in bodyfitted mls taylor gap; do echo "${m}_$bc | python3 run_trimmed_panel.py $m $bc 1:5"; done
  echo "gap_jump_$bc | SBM_GAP_JUMP=1 SHOWCASE_TAG=_jump python3 run_trimmed_panel.py gap $bc 1:5"; done)
$(for m in bodyfitted taylor gap; do echo "${m}_ss0_t0.2 | SHOWCASE_THICK=0.2 SHOWCASE_REFTAG=_t0.2 SHOWCASE_TAG=_t0.2 python3 run_trimmed_panel.py $m ss0 1:4"
  echo "${m}_ss0_t0.05_bf5 | SHOWCASE_REFTAG=_bf5 SHOWCASE_TAG=_t0.05_bf5 python3 run_trimmed_panel.py $m ss0 1:4"; done)
EOF2
echo "cost | python3 run_cost_table.py" | run_jobs 1
# references (included in results/): python3 run_trimmed_panel.py bodyfitted <clamped|ss0|clampfree> 6 --ref
# (clampfree about 42 GB); SHOWCASE_THICK=0.2 SHOWCASE_REFTAG=_t0.2 ... bodyfitted ss0 6 --ref;
# SHOWCASE_REFTAG=_bf5 ... bodyfitted ss0 5 --ref
