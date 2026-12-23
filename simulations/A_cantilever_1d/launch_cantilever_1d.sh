#!/bin/bash
# Appendix A: one-dimensional model of the clamped cantilever, Table A.7 (columns M = 16, 64, 256; t = 1 and 0.01;
# no Kratos needed, about 1 min each). Rows 1-3 with the first-order shift, rows 4-6 with the second-order shift
# of Eq. (4.4) (TOY_C1=1): taylor, gap and gap_ext (strip shear) of the printed tables.
cd "$(dirname "$0")"; source ../../env/env.sh
mkdir -p logs
python3 run_table_a7.py | tee logs/table_a7_first_order_shift.log
TOY_C1=1 python3 run_table_a7.py | tee logs/table_a7_second_order_shift.log
