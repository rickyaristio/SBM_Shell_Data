import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("run_shell_benchmark", "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations/run_shell_benchmark.py")
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
rs.install_capture(os.path.join(HERE, "fields"), "bodyfitted")
os.chdir(HERE); sys.path.insert(0, HERE)
import run_all as drv
drv.N_VECT = [int(os.environ.get("HOOK_N", "256"))]
sys.argv = ["run_all.py", "bodyfitted"]
drv.main()
