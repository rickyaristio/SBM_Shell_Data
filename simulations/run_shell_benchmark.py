"""
Rerun of the Section 5.3 benchmarks with the current build and ONE penalty coefficient, gamma = 10, for every
SBM variant and for weak conforming (Nitsche) in every benchmark -- the same setting as Section 5.1.

Runs the benchmark's own driver (<benchmark>/<method_dir>/run_all.py, unchanged) with gamma forced
to 10: the drivers take gamma as a keyword default of run_sbm / run_nitsche (or, for the Raasch
hook, the module constant GAMMA), and _run calls them without passing gamma, so rebinding them here
is enough. Strong conforming (body-fitted) does not use gamma and is not rerun.

Usage (any directory):  python3 run_shell_benchmark.py <benchmark_dir> <method> [--capture] [--n256]
   --capture: after every solve, save the solution field to
              <benchmark_dir>/fields_2026-10-01/<method>_<mesh>.npz (nodes, displacements,
              triangle connectivity, ACTIVE flags) for the L2 / point-A post-processing
              (compute_l2_shell.py). Hooks StructuralMechanicsAnalysis.Finalize, so the drivers
              themselves are unchanged.
   --n256:    Z-section only: also run the existing N=256 meshes.
   --outdir DIR: variant runs (e.g. Gap-SBM ablations with the element's SBM_GAP_* switches): every
              data file of the driver directory is saved first; afterwards new/changed files are moved
              to DIR (captures go to DIR/fields) and the originals restored, so paper data is untouched.
   --surface-load-to-elements: before each solve, copy SURFACE_LOAD (nodal average, or the value of
              the condition on the same nodes) onto each element, for the element's SBM_GAP_LOAD switch.
   --only N:  run only mesh level N (e.g. to finish an interrupted capture); the driver's own
              table_*/figure_* files are restored afterwards, so the full-sweep tables survive.
   benchmark_dir: 5_3_1_scordelis_lo_roof, 5_3_2_twisted_beam, 5_3_3_z_section, 5_3_4_raasch_hook,
                  5_3_5_hyperbolic_paraboloid, 5_3_6_hyperboloid
   method:        nitsche | mls | taylor | gap
"""
import functools
import importlib
import inspect
import os
import sys

GAMMA = float(os.environ.get("RERUN_GAMMA", "10.0"))   # RERUN_GAMMA: diagnostic override (2026-12-04)
HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = {"bodyfitted": "bodyfitted", "nitsche": "nitsche", "mls": "sbm_mls", "taylor": "sbm_taylor", "gap": "sbm_gap"}


def install_capture(out_dir, method):
    """Record nodes, displacements, triangles and ACTIVE flags after every solve."""
    import numpy as np
    import KratosMultiphysics as KM
    from KratosMultiphysics.StructuralMechanicsApplication import structural_mechanics_analysis as sma
    os.makedirs(out_dir, exist_ok=True)
    original = sma.StructuralMechanicsAnalysis.Finalize

    def finalize(self):
        mp = self._GetSolver().GetComputingModelPart()
        name = self.project_parameters["problem_data"]["problem_name"].GetString()
        nodes = list(mp.Nodes)
        idx = {n.Id: i for i, n in enumerate(nodes)}
        xyz = np.array([[n.X0, n.Y0, n.Z0] for n in nodes])
        disp = np.array([list(n.GetSolutionStepValue(KM.DISPLACEMENT)) for n in nodes])
        tris, active = [], []
        for e in mp.Elements:
            g = e.GetGeometry()
            if len(g) == 3:
                tris.append([idx[g[k].Id] for k in range(3)])
                active.append(e.Is(KM.ACTIVE) if e.IsDefined(KM.ACTIVE) else True)
        np.savez(os.path.join(out_dir, f"{method}_{name}.npz"), xyz=xyz, disp=disp,
                 tris=np.array(tris), active=np.array(active))
        original(self)

    sma.StructuralMechanicsAnalysis.Finalize = finalize


def install_surface_load_to_elements():
    """Element value SURFACE_LOAD := nodal average (if nodal) or the condition's value on the same nodes."""
    import KratosMultiphysics as KM
    import KratosMultiphysics.StructuralMechanicsApplication as SMA
    from KratosMultiphysics.StructuralMechanicsApplication import structural_mechanics_analysis as sma
    original = sma.StructuralMechanicsAnalysis.InitializeSolutionStep

    def initialize_solution_step(self):
        original(self)
        mp = self._GetSolver().GetComputingModelPart()
        by_nodes = {}
        for c in mp.Conditions:
            if c.Has(SMA.SURFACE_LOAD):
                by_nodes[tuple(sorted(n.Id for n in c.GetGeometry()))] = c.GetValue(SMA.SURFACE_LOAD)
        nodal = mp.NumberOfNodes() > 0 and next(iter(mp.Nodes)).SolutionStepsDataHas(SMA.SURFACE_LOAD)
        for e in mp.Elements:
            g = e.GetGeometry()
            key = tuple(sorted(n.Id for n in g))
            if key in by_nodes:
                e.SetValue(SMA.SURFACE_LOAD, by_nodes[key])
            elif nodal:
                v = [sum(n.GetSolutionStepValue(SMA.SURFACE_LOAD)[k] for n in g) / len(g) for k in range(3)]
                e.SetValue(SMA.SURFACE_LOAD, v)

    sma.StructuralMechanicsAnalysis.InitializeSolutionStep = initialize_solution_step


def install_property_overrides():
    """Diagnostic (2026-12-04, Collins detour): RERUN_PROP_GAMMA sets PENALTY_COEFFICIENT on Properties(1) after the
    driver's own boundary conditions (iGap ignores the drivers' gamma); RERUN_THICKNESS sets THICKNESS before Initialize."""
    import KratosMultiphysics as KM
    from KratosMultiphysics.StructuralMechanicsApplication import structural_mechanics_analysis as sma
    gamma, thick = os.environ.get("RERUN_PROP_GAMMA"), os.environ.get("RERUN_THICKNESS")
    if thick:
        orig_mip = sma.StructuralMechanicsAnalysis.ModifyInitialProperties
        def mip(self):
            orig_mip(self)
            for prop in self._GetSolver().GetComputingModelPart().Properties:
                prop.SetValue(KM.THICKNESS, float(thick))
        sma.StructuralMechanicsAnalysis.ModifyInitialProperties = mip
    if gamma:
        orig_cmp = sma.StructuralMechanicsAnalysis.ChangeMaterialProperties
        def cmp_(self):
            orig_cmp(self)
            for prop in self._GetSolver().GetComputingModelPart().Properties:
                prop.SetValue(KM.PENALTY_COEFFICIENT, float(gamma))
        sma.StructuralMechanicsAnalysis.ChangeMaterialProperties = cmp_
    print(f"[run_shell_benchmark] property overrides: PENALTY_COEFFICIENT={gamma} THICKNESS={thick}", flush=True)


def snapshot(directory):
    out = {}
    for f in os.listdir(directory):
        path = os.path.join(directory, f)
        if os.path.isfile(path) and not f.endswith((".mdpa", ".py")):
            with open(path, "rb") as fh:
                out[f] = fh.read()
    return out


def main():
    bench, method = sys.argv[1], sys.argv[2]
    outdir = None
    if "--outdir" in sys.argv:
        outdir = os.path.abspath(os.path.join(HERE, sys.argv[sys.argv.index("--outdir") + 1]))
        os.makedirs(outdir, exist_ok=True)
    if "--capture" in sys.argv:
        install_capture(os.path.join(outdir, "fields") if outdir else os.path.join(HERE, bench, "fields_2026-10-01"), method)
    if "--surface-load-to-elements" in sys.argv:
        install_surface_load_to_elements()
    if os.environ.get("RERUN_PROP_GAMMA") or os.environ.get("RERUN_THICKNESS"):
        install_property_overrides()
    if method == "gap":                                # iGap: Collins nodal construction needs nodal NORMAL (2026-12-04)
        sys.path.insert(0, HERE)
        import igap_nodal_normals
        igap_nodal_normals.install()
    if os.environ.get("SBM_GAP_JUMP"):                 # Gap-SBM jump terms (test implementation)
        import importlib.util as importlib_util
        spec = importlib_util.spec_from_file_location("run_flat_plate", os.path.join(HERE, "5_1_flat_plate", "run_flat_plate.py"))
        run_flat_plate = importlib_util.module_from_spec(spec)
        spec.loader.exec_module(run_flat_plate)
        run_flat_plate.install_gap_jump_conditions()
    os.chdir(os.path.join(HERE, bench, DIRS[method]))
    before = snapshot(".") if outdir else None
    sys.path.insert(0, ".")
    drv = importlib.import_module("run_all")
    if "--n256" in sys.argv and 256 not in drv.N_VECT:
        drv.N_VECT = list(drv.N_VECT) + [256]
        if hasattr(drv, "N_TO_M"):
            drv.N_TO_M.setdefault(256, 256)

    saved = {}
    if "--nmax" in sys.argv:                       # audit 2026-12-03: skip the finest (memory-heavy) levels
        nmax = int(sys.argv[sys.argv.index("--nmax") + 1])
        drv.N_VECT = [n for n in drv.N_VECT if n <= nmax]
    if "--only" in sys.argv:
        drv.N_VECT = [int(sys.argv[sys.argv.index("--only") + 1])]
        saved = {f: open(f, "rb").read() for f in os.listdir(".")
                 if f.startswith(("table_", "figure_")) and os.path.isfile(f)}

    forced = []
    for fname in ("run_sbm", "run_nitsche"):
        f = getattr(drv, fname, None)
        if f is not None and "gamma" in inspect.signature(f).parameters:
            setattr(drv, fname, functools.partial(f, gamma=GAMMA))
            forced.append(fname)
    for const in ("GAMMA", "GAMMA_SBM", "GAMMA_NITSCHE"):
        if hasattr(drv, const):
            setattr(drv, const, GAMMA)
            forced.append(const)
    print(f"[run_shell_benchmark] {bench} {method}: gamma = {GAMMA} via {forced}", flush=True)
    if not forced and method != "bodyfitted":
        raise RuntimeError("no gamma hook found -- refusing to run with the driver's own gamma")

    sys.argv = ["run_all.py", method]
    try:
        drv.main()
    finally:
        for f, data in saved.items():
            with open(f, "wb") as fh:
                fh.write(data)
        if before is not None:
            import shutil
            after = snapshot(".")
            for f, data in after.items():
                if before.get(f) != data:
                    shutil.copyfile(f, os.path.join(outdir, f))
                    if f not in before:
                        os.remove(f)
            for f, data in before.items():
                if after.get(f) != data:
                    with open(f, "wb") as fh:
                        fh.write(data)


if __name__ == "__main__":
    main()
