"""Hyperboloid, clamped only, one mesh level N (env HYP_N) for one method (argv[1]), with field capture to
../fields_2026-10-01/ and gamma = 10 enforced exactly as run_shell_benchmark.py does. Runs in a scratch copy of the method
folder (../n256/work_<method>) so that the method's own tables are untouched."""
import functools, inspect, os, shutil, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); BENCH = os.path.dirname(HERE)
method = sys.argv[1]; N = int(os.environ["HYP_N"])
DIRS = {"bodyfitted": "bodyfitted", "nitsche": "nitsche", "mls": "sbm_mls", "taylor": "sbm_taylor", "gap": "sbm_gap"}
work = os.path.join(HERE, f"work_{method}" + os.environ.get("HYP_TAG", "")); os.makedirs(work, exist_ok=True)
src = os.path.join(BENCH, DIRS[method])
for f in os.listdir(src):
    if f.endswith((".py", ".json")) and not f.startswith("table"):
        shutil.copy(os.path.join(src, f), work)
spec = importlib.util.spec_from_file_location("run_shell_benchmark", "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations/run_shell_benchmark.py")
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
rs.install_capture(os.environ.get("HYP_FIELDS", os.path.join(BENCH, "fields_2026-10-01")), method)
if os.environ.get("HYP_T"):                 # thickness study: override THICKNESS in the work copy only
    import json
    mf = os.path.join(work, "StructuralMaterials.json"); m = json.load(open(mf))
    m["properties"][0]["Material"]["Variables"]["THICKNESS"] = float(os.environ["HYP_T"]); json.dump(m, open(mf, "w"), indent=2)
if method == "gap":                                # iGap: Collins nodal construction needs nodal NORMAL (2026-12-04)
    sys.path.insert(0, "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations")
    import igap_nodal_normals
    igap_nodal_normals.install()
if os.environ.get("SBM_GAP_JUMP"):                 # full Gap-SBM: jump terms, as in run_shell_benchmark.py (2026-12-22)
    spec61 = importlib.util.spec_from_file_location("run_flat_plate", "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations/5_1_flat_plate/run_flat_plate.py")
    r61 = importlib.util.module_from_spec(spec61); spec61.loader.exec_module(r61); r61.install_gap_jump_conditions()
os.chdir(work); sys.path.insert(0, work)
import run_all as drv
for fname in ("run_sbm", "run_nitsche"):
    f = getattr(drv, fname, None)
    if f is not None and "gamma" in inspect.signature(f).parameters:
        setattr(drv, fname, functools.partial(f, gamma=rs.GAMMA))
for const in ("GAMMA", "GAMMA_SBM", "GAMMA_NITSCHE"):
    if hasattr(drv, const): setattr(drv, const, rs.GAMMA)
drv.N_VECT, drv.N_VECT_CLAMPED = [], [N]
drv.CASES = [("clamped", drv.E_REF_CLAMPED, [N])]
sys.argv = ["run_all.py", method]
drv.main()
