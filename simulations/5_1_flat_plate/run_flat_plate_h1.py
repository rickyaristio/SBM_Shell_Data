"""
H1 seminorm of the deflection for Section 5.1 (Scovazzi review, 2026-12-03): runs the unchanged drivers of
run_flat_plate.py (same settings: gamma = 10, aligned meshes, DSG) and records, next to their L2 error, the H1 seminorm
|u_z,h - u_z|_1 over the computed (active) elements (3-point rule, constant P1 gradient).
Usage: python3 run_flat_plate_h1.py <cantilever|simply_supported> <bodyfitted|nitsche|mls|taylor|gap> <t>
Writes h1_2026-12-03/<case>_<method>_t<t>.json
"""
import importlib, json, math, os, sys
import KratosMultiphysics as KM

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = {"bodyfitted": "bodyfitted", "nitsche": "nitsche", "mls": "sbm_mls", "taylor": "sbm_taylor", "gap": "sbm_gap"}
FTYPE = {"mls": 0, "taylor": 1, "gap": 2}
_GP = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]


def dw_cantilever(x, t, E=200000.0, L=4.0, P=1.0):
    return 2.0 * P * (6.0 * L * x - 3.0 * x * x) / (E * t ** 3) + 2.4 * P / (E * t)


def dw_ss(x, t):
    return (48.0 - 3.0 * x * x) / (200000.0 * t ** 3) + 1.2 / (200000.0 * t)


PARTS = []


def h1_seminorm(mp, t, dw, check_active):
    tot = 0.0; parts = {"gx": 0.0, "gy": 0.0, "gx_clamp": 0.0, "gy_clamp": 0.0}
    xmin = min(n.X0 for e in mp.Elements if (not check_active or e.Is(KM.ACTIVE)) for n in e.GetGeometry())
    for e in mp.Elements:
        if check_active and not e.Is(KM.ACTIVE):
            continue
        g = e.GetGeometry(); x = [n.X0 for n in g]; y = [n.Y0 for n in g]
        w = [n.GetSolutionStepValue(KM.DISPLACEMENT_Z) for n in g]
        a2 = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
        gx = ((y[1] - y[2]) * w[0] + (y[2] - y[0]) * w[1] + (y[0] - y[1]) * w[2]) / a2
        gy = ((x[2] - x[1]) * w[0] + (x[0] - x[2]) * w[1] + (x[1] - x[0]) * w[2]) / a2
        hx = max(x) - min(x)
        for l1, l2, l3 in _GP:
            xg = l1 * x[0] + l2 * x[1] + l3 * x[2]
            ex, ey = abs(a2) / 6.0 * (gx - dw(xg, t)) ** 2, abs(a2) / 6.0 * gy ** 2
            tot += ex + ey; parts["gx"] += ex; parts["gy"] += ey
            if min(x) < xmin + 1.5 * hx:
                parts["gx_clamp"] += ex; parts["gy_clamp"] += ey
            col = int(round((min(x) - xmin) / hx))
            if col < 4:
                key = f"col{col}"; parts[key] = max(parts.get(key, 0.0), abs(gx - dw(xg, t)) ** 2)
    if os.environ.get("H1_DUMP"):                      # diagnostic: first-column elements
        rows = []
        for e in mp.Elements:
            if check_active and not e.Is(KM.ACTIVE):
                continue
            g = e.GetGeometry(); x = [n.X0 for n in g]; y = [n.Y0 for n in g]
            if min(x) > xmin + 1e-12:
                continue
            w = [n.GetSolutionStepValue(KM.DISPLACEMENT_Z) for n in g]; th = [n.GetSolutionStepValue(KM.ROTATION_Y) for n in g]
            a2 = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
            gx = ((y[1] - y[2]) * w[0] + (y[2] - y[0]) * w[1] + (y[0] - y[1]) * w[2]) / a2
            xc = sum(x) / 3; rows.append((sum(y) / 3, xc, gx, dw(xc, t), sorted(zip(x, y, w, th))))
        rows.sort()
        print(f"   DUMP n={len(rows)} xmin={xmin:.5f}", flush=True)
        for r in rows[:2] + rows[len(rows)//2: len(rows)//2 + 2]:
            print(f"     y={r[0]:+.4f} xc={r[1]:.5f} gx={r[2]:.4e} exact={r[3]:.4e} nodes(x,y,w,th_y)=" + " ".join(f"({a:.4f},{b:.3f},{c:.3e},{d:.3e})" for a, b, c, d in r[4]), flush=True)
    PARTS.append({k: math.sqrt(v) for k, v in parts.items()})
    return math.sqrt(tot)


def main():
    case, method, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
    out_dir = os.environ.get("H1_61_OUT", os.path.join(HERE, "h1_2026-12-03")); os.makedirs(out_dir, exist_ok=True)
    os.chdir(os.path.join(HERE, case, "aligned_mesh", DIRS[method]))
    sys.path.insert(0, ".")
    sys.path.insert(0, HERE)
    import run_flat_plate
    if method == "gap":                                # iGap: nodal NORMAL for the Collins nodal shift, as in run_flat_plate.py (2026-12-07)
        sys.path.insert(0, os.path.dirname(HERE))
        import igap_nodal_normals
        igap_nodal_normals.install()
    if os.environ.get("SBM_GAP_JUMP"):                # full Gap-SBM: jump terms (2026-12-22)
        run_flat_plate.install_gap_jump_conditions()
    driver = importlib.import_module("run_all" if case == "cantilever" else "run_ss")
    name = "compute_l2" if case == "cantilever" else "compute_l2_ss"
    dw = dw_cantilever if case == "cantilever" else dw_ss
    orig = getattr(driver, name)
    h1 = []

    l2_active = []

    def wrapped(mp, *a, **k):
        # SBM drivers call the L2 routine with check_active=False, i.e. including the cut strip whose outer nodes are
        # not solved (zero); H1 and the additional L2 are taken over the ACTIVE elements only (2026-12-03)
        chk = method in FTYPE
        h1.append(h1_seminorm(mp, t, dw, chk))
        l2_active.append(orig(mp, t, check_active=chk))
        return orig(mp, *a, **k)
    setattr(driver, name, wrapped)
    if case == "simply_supported":
        driver.GAMMA = run_flat_plate.GAMMA_SBM
    mat = {"SHELL_SHEAR_FORMULATION": 0}
    if method in FTYPE:
        mat["PENALTY_COEFFICIENT"] = run_flat_plate.GAMMA_SBM
    run_flat_plate.set_material(**mat)
    if method == "bodyfitted":
        errs, _ = driver.run_body_fitted(t)
    elif method == "nitsche":
        errs, _ = driver.run_nitsche(t)
    else:
        errs, _ = driver.run_sbm(t, FTYPE[method])
    run_flat_plate.set_material(THICKNESS=1.0, SHELL_SHEAR_FORMULATION=0)
    h = driver.H_VECT
    rates = [round(math.log(h1[i] / h1[i + 1]) / math.log(h[i] / h[i + 1]), 3) for i in range(len(h1) - 1)]
    json.dump({"case": case, "method": method, "t": t, "h_vect": h, "l2": errs, "l2_active": l2_active, "h1": h1, "h1_rates": rates},
              open(os.path.join(out_dir, f"{case}_{method}_t{t:g}.json"), "w"), indent=2)
    for i, pp in enumerate(PARTS):
        print(f"   level {i}: " + "  ".join(f"{k} {v:.3e}" for k, v in pp.items()), flush=True)
    print(f"[{case} {method} t={t:g}] H1 {['%.3e' % v for v in h1]} rates {rates}", flush=True)


if __name__ == "__main__":
    main()
