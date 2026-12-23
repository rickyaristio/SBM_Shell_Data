#!/bin/bash
# 5.3 Shell benchmarks: Scordelis-Lo roof, twisted beam, Z-section, Raasch hook, hyperbolic paraboloid, hyperboloid.
# Every benchmark keeps one folder per method; runs in the same method folder share its StructuralMaterials.json, so
# iGap-SBM and full Gap-SBM (both in sbm_gap/) run as one chain. The hook needs about 35 GB, the others about 20 GB.
cd "$(dirname "$0")"; source ./launch_common.sh
B1=5_3_1_scordelis_lo_roof; B2=5_3_2_twisted_beam; B3=5_3_3_z_section; B4=5_3_4_raasch_hook; B5=5_3_5_hyperbolic_paraboloid
B6=5_3_6_hyperboloid
opt() { case $1 in $B3) echo "--capture --n256";; $B4|$B5|$B6) echo "--capture";; *) echo "";; esac; }
run_jobs ${JOBS:-3} <<EOF2
$(for b in $B1 $B2 $B3 $B4 $B5 $B6; do o=$(opt $b)
  for m in bodyfitted nitsche mls taylor; do echo "${b}_$m | python3 run_shell_benchmark.py $b $m $o"; done
  echo "${b}_gap | python3 run_shell_benchmark.py $b gap $o; SBM_GAP_JUMP=1 python3 run_shell_benchmark.py $b gap $o --outdir $b/gapjump"; done)
EOF2
# Scordelis-Lo roof, extra level N = 512 against the N = 1024 reference (about 30 GB each)
run_jobs ${JOBS_HEAVY:-2} <<EOF2
$(for m in bodyfitted nitsche mls taylor gap; do echo "${B1}_n512_$m | cd $B1 && python3 run_scordelis_n512.py $m"; done)
EOF2
# hyperboloid, N = 256 (about 40 GB each), in scratch copies n256/work_<method>
run_jobs ${JOBS_HEAVY:-2} <<EOF2
$(for m in bodyfitted nitsche mls taylor gap; do echo "${B6}_n256_$m | HYP_N=256 python3 $B6/n256/run_n256.py $m"; done)
${B6}_n256_gap_jump | SBM_GAP_JUMP=1 HYP_N=256 HYP_TAG=_jump HYP_FIELDS=$PWD/$B6/gapjump/fields python3 $B6/n256/run_n256.py gap
EOF2
# references (included): hyperboloid Strong conforming N = 512 and hook Strong conforming N = 512
#   HYP_N=512 HYP_TAG=_512 python3 5_3_6_hyperboloid/n256/run_n256.py bodyfitted
#   HOOK_N=512 python3 5_3_4_raasch_hook/n512_reference/run_strong_n512.py
