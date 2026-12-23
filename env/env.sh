# Source before running anything: Kratos venv (built from ../kratos), MKL, one thread (PARDISO results depend on it).
source /home/aristio/python_venv/sbm_gcc_Release/bin/activate          # adapt: your venv with the Kratos build
export LD_LIBRARY_PATH=/opt/intel/oneapi/2024.2/lib:$LD_LIBRARY_PATH   # adapt: your Intel oneAPI / MKL lib dir
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1                              # REQUIRED: MKL threading changes PARDISO results
