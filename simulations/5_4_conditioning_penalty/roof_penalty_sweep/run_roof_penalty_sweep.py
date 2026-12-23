"""
Lower-bound check (2026-12-04, Collins detour).  For the penalty limit alpha -> inf the Taylor-SBM solution lies in
V_X = null(P_X), P_X = dK/dalpha (X = Gauss or midpoint).  Hence, in ANY norm, err_X >= dist(u, V_X); V_G subset V_M.
Computes dist(u, V_G), dist(u, V_M) and the actual errors of the current run, in the energy (semi)norm of the uncut
active elements, against a fine body-fitted reference (displacements AND rotations).

  IC_MODE=ref  : python3 lower_bound_check.py   -> bodyfitted run, saves collins/lb_ref_<N>.npz
  IC_MODE=sbm  : python3 lower_bound_check.py   -> Taylor run (SBM_EDGE_MIDPOINT decides the rule of the solve)
Env: IC_NMAX, IC_REF_N, RERUN_GAMMA, RERUN_THICKNESS (passed through run_shell_benchmark), IC_TAG (output label)
"""
import os, sys, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
HERE = "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations"
OUT = os.path.join(HERE, "5_4_conditioning_penalty/roof_penalty_sweep")
sys.path.insert(0, HERE)
# Since option B (2026-12-04) the default penalty is midpoint; "gauss" here must mean the full 2-point rule.
# alpha sweep (2026-12-07): IC_SOLVE_RULE=gauss (full 2-point incl. penalty) or B (option B, midpoint penalty)
if os.environ.get("IC_SOLVE_RULE", "gauss") == "gauss":
    os.environ["SBM_PENALTY_GAUSS"] = "1"
import KratosMultiphysics as KM
from KratosMultiphysics.StructuralMechanicsApplication import structural_mechanics_analysis as sma

MODE = os.environ.get("IC_MODE", "sbm")
TAG = os.environ.get("IC_TAG", "t0.25")
COMPS = [KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z, KM.ROTATION_X, KM.ROTATION_Y, KM.ROTATION_Z]
orig_finalize = sma.StructuralMechanicsAnalysis.Finalize


def nodal(mp):
    nodes = list(mp.Nodes)
    xyz = np.array([[n.X0, n.Y0, n.Z0] for n in nodes])
    u = np.array([[n.GetSolutionStepValue(v) for v in COMPS] for n in nodes])
    fixed = np.array([[n.IsFixed(v) for v in COMPS] for n in nodes])
    return nodes, xyz, u, fixed


def surf(xyz):                      # cylinder, axis Y: (Y, arc angle)
    return np.c_[xyz[:, 1], np.arctan2(xyz[:, 0], xyz[:, 2])]


def lhs(e, pi):
    A = KM.Matrix(); b = KM.Vector()
    e.CalculateLocalSystem(A, b, pi)
    return np.array(A)


def finalize(self):
    mp = self._GetSolver().GetComputingModelPart()
    name = self.project_parameters["problem_data"]["problem_name"].GetString()
    nodes, xyz, u, fixed = nodal(mp)
    if MODE == "ref":
        np.savez(os.path.join(OUT, f"lb_ref_{TAG}_{name}.npz"), xyz=xyz, u=u)
        print(f"[lb] saved reference {name}, n_nodes={len(nodes)}", flush=True)
        return orig_finalize(self)
    ref = np.load(os.path.join(OUT, os.environ["IC_REF_FILE"]))
    from scipy.interpolate import LinearNDInterpolator
    interp = LinearNDInterpolator(surf(ref["xyz"]), ref["u"])
    idx = {n.Id: i for i, n in enumerate(nodes)}
    pi = mp.ProcessInfo
    prop = mp.GetProperties(1)
    alpha0 = prop[KM.PENALTY_COEFFICIENT]
    ndof = 6 * len(nodes)
    Ki, Pg, Pm = ([], [], []), ([], [], []), ([], [], [])
    active_nodes = set()

    def add(T, e_dofs, M):
        r, c = np.meshgrid(e_dofs, e_dofs, indexing="ij")
        T[0].extend(r.ravel()); T[1].extend(c.ravel()); T[2].extend(M.ravel())

    _pg = os.environ.get("SBM_PENALTY_GAUSS"); os.environ["SBM_PENALTY_GAUSS"] = "1"
    for n in nodes:                       # assemble at the undeformed state (corotational: no geometric stiffness)
        for v in COMPS: n.SetSolutionStepValue(v, 0.0)
    cur = np.array([[n.X, n.Y, n.Z] for n in nodes])
    print(f"[lb] max |x - X0| before reset: {np.abs(cur - xyz).max():.3e}", flush=True)
    for i, n in enumerate(nodes):
        n.X, n.Y, n.Z = xyz[i]
    n_cut = 0
    for e in mp.Elements:
        if e.IsDefined(KM.ACTIVE) and not e.Is(KM.ACTIVE):
            continue
        g = e.GetGeometry()
        e_dofs = np.array([6 * idx[g[k].Id] + c for k in range(3) for c in range(6)])
        active_nodes.update(idx[g[k].Id] for k in range(3))
        P = {}
        for rule in ("gauss", "mid"):
            if rule == "mid": os.environ["SBM_EDGE_MIDPOINT"] = "1"
            else: os.environ.pop("SBM_EDGE_MIDPOINT", None)
            prop.SetValue(KM.PENALTY_COEFFICIENT, 1.0); K1 = lhs(e, pi)
            prop.SetValue(KM.PENALTY_COEFFICIENT, 0.0); K0 = lhs(e, pi)
            P[rule] = K1 - K0
        if os.environ.get("IC_SOLVE_MID"): os.environ["SBM_EDGE_MIDPOINT"] = "1"
        else: os.environ.pop("SBM_EDGE_MIDPOINT", None)
        if np.linalg.norm(P["gauss"]) > 0.0:
            n_cut += 1
            add(Pg, e_dofs, P["gauss"]); add(Pm, e_dofs, P["mid"])
        else:
            add(Ki, e_dofs, K0)
    prop.SetValue(KM.PENALTY_COEFFICIENT, alpha0)
    if _pg is None: os.environ.pop("SBM_PENALTY_GAUSS", None)
    for i, n in enumerate(nodes):
        for c, v in enumerate(COMPS): n.SetSolutionStepValue(v, u[i, c])
        n.X, n.Y, n.Z = cur[i]
    mk = lambda T: sp.csr_matrix((T[2], (T[0], T[1])), shape=(ndof, ndof))
    K, PG, PM = mk(Ki), mk(Pg), mk(Pm)
    act = np.array(sorted(active_nodes))
    dofs = np.array([6 * i + c for i in act for c in range(6)])
    free = dofs[~fixed[act].ravel()]
    uref = np.zeros((len(nodes), 6))
    uref[act] = interp(surf(xyz[act]))
    if np.isnan(uref[act]).any():
        bad = np.isnan(uref[act]).any(axis=1).sum()
        raise RuntimeError(f"{bad} active nodes outside the reference domain")
    ur = uref.ravel(); uh = u.ravel()
    Kf = K[free][:, free]
    enorm = lambda v: np.sqrt(max(v @ (Kf @ v), 0.0))
    scale = Kf.diagonal().mean()

    def dist(PX):
        PXf = PX[free][:, free]
        beta = 1e8 * scale / max(PXf.diagonal().max(), 1e-300)
        A = (Kf + beta * PXf + 1e-12 * scale * sp.identity(len(free))).tocsc()
        v = spla.spsolve(A, Kf @ ur[free])
        viol = np.sqrt(abs(v @ (PXf @ v))) / max(np.sqrt(abs(ur[free] @ (PXf @ ur[free]))), 1e-300)
        return enorm(ur[free] - v), viol

    dG, vG = dist(PG); dM, vM = dist(PM)
    err = enorm(ur[free] - uh[free]); unorm = enorm(ur[free])
    rule = os.environ.get("IC_SOLVE_RULE", "gauss")
    res = dict(mesh=name, rule=rule, alpha=alpha0, n_cut=n_cut, unorm=unorm, dist_G=dG, dist_M=dM, err=err,
               viol_G=vG, viol_M=vM)
    print(f"[lb] {TAG} {os.environ.get("IC_METHOD","taylor")} {name} solve={rule} alpha={alpha0:g}: |u|={unorm:.3e}  dist_G/|u|={dG/unorm:.3e}  "
          f"dist_M/|u|={dM/unorm:.3e}  err/|u|={err/unorm:.3e}  (constraint viol G {vG:.1e}, M {vM:.1e}, cut {n_cut})",
          flush=True)
    with open(os.path.join(OUT, f"lb_{TAG}.jsonl"), "a") as fh:
        fh.write(json.dumps(res) + "\n")
    orig_finalize(self)


sma.StructuralMechanicsAnalysis.Finalize = finalize
import run_shell_benchmark
method = "bodyfitted" if MODE == "ref" else os.environ.get("IC_METHOD", "taylor")
sys.argv = ["run_shell_benchmark.py", "5_3_1_scordelis_lo_roof", method, "--nmax", os.environ.get("IC_NMAX", "16"),
            "--outdir", f"5_4_conditioning_penalty/roof_penalty_sweep/lb_{MODE}_{TAG}"]
run_shell_benchmark.main()
