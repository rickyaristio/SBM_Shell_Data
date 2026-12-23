"""
Rerun of all Section 5.1 (flat plate) results, for its tables and
figures.

One call runs one method of one case (they live in separate directories, and the drivers write
StructuralMaterials.json in place, so different thicknesses of the SAME directory must run in
sequence; different directories can run in parallel):

    python3 run_flat_plate.py <cantilever|simply_supported> <bodyfitted|nitsche|mls|taylor|gap> \
                        <dsg|naive> <t1> [<t2> ...]

Settings, identical for every SBM variant and both cases:
  PENALTY_COEFFICIENT = 10 (the dimensionless gamma of Section 4), aligned meshes (d/h = 0.5),
  SHELL_SHEAR_FORMULATION = 0 (DSG) or 1 (naive), both read from StructuralMaterials.json.
Body-fitted / weak conforming keep their own penalty values.

Results: rerun_2026-09-30/<case>_<method>_<shear>_t<t>.json  (h_vect, errs, disps, rates).
"""
import importlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RERUN61_OUT", os.path.join(HERE, "rerun_2026-09-30"))   # override: ablation studies
DIRS = {"bodyfitted": "bodyfitted", "nitsche": "nitsche", "mls": "sbm_mls", "taylor": "sbm_taylor", "gap": "sbm_gap"}
FTYPE = {"mls": 0, "taylor": 1, "gap": 2}
GAMMA_SBM = float(os.environ.get("RERUN61_GAMMA", "10.0"))   # override: sensitivity studies


def set_material(**values):
    with open("StructuralMaterials.json") as f:
        d = json.load(f)
    d["properties"][0]["Material"]["Variables"].update(values)
    with open("StructuralMaterials.json", "w") as f:
        json.dump(d, f, indent=2)


def install_gap_jump_conditions():
    """SBM_GAP_JUMP=1: add the Gap-SBM jump-term conditions (test implementation) before the first solve."""
    import KratosMultiphysics.StructuralMechanicsApplication as SMA
    from KratosMultiphysics.StructuralMechanicsApplication import structural_mechanics_analysis as sma
    original = sma.StructuralMechanicsAnalysis.InitializeSolutionStep

    def initialize_solution_step(self):
        mp = self._GetSolver().GetComputingModelPart()
        if not mp.HasSubModelPart("GapJumps"):
            SMA.CreateSbmGapJumpConditions(mp, mp.CreateSubModelPart("GapJumps"))
        original(self)

    sma.StructuralMechanicsAnalysis.InitializeSolutionStep = initialize_solution_step


def main():
    case, method, shear = sys.argv[1], sys.argv[2], sys.argv[3]
    if method == "gap":                                # iGap: Collins nodal construction needs nodal NORMAL (2026-12-04)
        sys.path.insert(0, "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations")
        import igap_nodal_normals
        igap_nodal_normals.install()
    if os.environ.get("SBM_GAP_JUMP"):
        install_gap_jump_conditions()
    thicknesses = [float(t) for t in sys.argv[4:]]
    os.makedirs(OUT, exist_ok=True)
    os.chdir(os.path.join(HERE, case, "aligned_mesh", DIRS[method]))
    sys.path.insert(0, ".")
    driver = importlib.import_module("run_all" if case == "cantilever" else "run_ss")
    if case == "simply_supported":
        driver.GAMMA = GAMMA_SBM                       # run_ss writes its own GAMMA into the materials

    shear_id = {"dsg": 0, "naive": 1}[shear]
    for t in thicknesses:
        mat = {"SHELL_SHEAR_FORMULATION": shear_id}
        if method in FTYPE:
            mat["PENALTY_COEFFICIENT"] = GAMMA_SBM
        set_material(**mat)
        if method == "bodyfitted":
            errs, disps = driver.run_body_fitted(t)
        elif method == "nitsche":
            errs, disps = driver.run_nitsche(t)
        else:
            errs, disps = driver.run_sbm(t, FTYPE[method])
        h = driver.H_VECT
        rates = [round(math.log(errs[i] / errs[i + 1]) / math.log(h[i] / h[i + 1]), 3)
                 if errs[i] and errs[i + 1] else None for i in range(len(errs) - 1)]
        path = os.path.join(OUT, f"{case}_{method}_{shear}_t{t:g}.json")
        with open(path, "w") as f:
            json.dump({"case": case, "method": method, "shear": shear, "t": t, "gamma": GAMMA_SBM
                       if method in FTYPE else None, "h_vect": h, "errs": errs, "disps": disps,
                       "rates": rates}, f, indent=2)
        print(f"[{case} {method} {shear} t={t:g}] rates = {rates}", flush=True)

    set_material(THICKNESS=1.0, SHELL_SHEAR_FORMULATION=0)   # leave the directory in its default state


if __name__ == "__main__":
    main()
