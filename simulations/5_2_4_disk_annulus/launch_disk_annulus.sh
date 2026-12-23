#!/bin/bash
# 5.2.4 Immersed disk and annulus, t = 0.1, levels 0-5: nonhomogeneous Dirichlet data on the whole rim (D), moment (M)
# and shear (S) data on the right half, and the annulus with a free inner circle (F); fields captured for the
# boundary-error and H1 tables (boundary_norms.py, h1_fields.py of the replication package).
cd "$(dirname "$0")"; source ../launch_common.sh
run_jobs ${JOBS:-4} <<EOF2
$(for c in D M S; do case $c in D) E="NH_ALLD=1";; M) E="NH_NMASK=moment";; S) E="NH_NMASK=shear";; esac
  for m in mls taylor gap; do echo "${m}_$c | NH_CAPTURE=1 $E NH_TAG=_sec_$c python3 run_disk_annulus.py $m 0.1 5"; done
  echo "gap_jump_$c | NH_CAPTURE=1 $E SBM_GAP_JUMP=1 NH_TAG=_sec_${c}_jump python3 run_disk_annulus.py gap 0.1 5"; done)
$(for c in dirichlet moment shear; do echo "strong_$c | NH_CAPTURE=1 python3 run_disk_annulus_strong.py $c 0.1 5"; done)
$(A="NH_GEOM=annulus NH_NMASK=free NH_CAPTURE=1"; for m in mls taylor gap; do echo "${m}_annulus | $A NH_TAG=_ann_F python3 run_disk_annulus.py $m 0.1 5"; done
  echo "gap_jump_annulus | $A SBM_GAP_JUMP=1 NH_TAG=_ann_F_jump python3 run_disk_annulus.py gap 0.1 5"
  echo "strong_annulus | NH_GEOM=annulus NH_CAPTURE=1 NH_TAG=_ann python3 run_disk_annulus_strong.py free 0.1 5")
EOF2
