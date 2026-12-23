"""
Small-cut comparison for Section 5.4: an unfitted (cut-element) discretization of the flat cantilever, on the same background
mesh and the same boundary positions as the SBM boundary-position study (run_condition_boundary_position.py, level 4, t = 1).

  - every element with a part inside the domain x > x_b is kept; with constant strains (flat triangle, DSG), the stiffness of a
    cut element is exactly its full Kratos stiffness (ShellThickElementCorotational3D3N, the Strong conforming element) times the
    area fraction inside the domain;
  - the clamping on the cut line x = x_b is imposed by a penalty, beta = alpha rho / h with the block scaling of the SBM penalty
    (rho_u = diag(|D_m|, |D_m|, |D_s|), rho_theta = |D_b|), two Gauss points per cut segment, no stabilization of small cuts.
Usage: python3 run_cut_element_comparison.py [alpha]   ->  results/run_cut_element_comparison.json (kappa, scaled kappa, tip deflection vs exact)
"""
import json
import math
import os
import sys

import numpy as np
import scipy.sparse as sp

import KratosMultiphysics as KM
import KratosMultiphysics.StructuralMechanicsApplication as SMA

import condition_number_hook as sc

HERE = os.path.dirname(os.path.abspath(__file__))
MESH = os.path.join(HERE, "flat_copy", "cantilever", "aligned_mesh", "sbm_taylor", "cook_membrane_sbm_aligned_4.mdpa")
E_, NU, T, L, P = 200000.0, 0.0, 1.0, 4.0, 1.0
ALPHA = float(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 10.0
RATIOS = [0.999, 0.9, 0.75, 0.5, 0.25, 0.1, 0.01, 0.001]
VARS = (KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z, KM.ROTATION_X, KM.ROTATION_Y, KM.ROTATION_Z)


def read_mdpa(path):
    lines = open(path).read().splitlines()
    i = lines.index("Begin Nodes")
    nodes = {}
    for ln in lines[i + 1:]:
        if ln.startswith("End Nodes"):
            break
        a = ln.split()
        nodes[int(a[0])] = (float(a[1]), float(a[2]), float(a[3]))
    i = [k for k, l in enumerate(lines) if l.startswith("Begin Elements")][0]
    tris = []
    for ln in lines[i + 1:]:
        if ln.startswith("End Elements"):
            break
        a = ln.split()
        tris.append(tuple(int(x) for x in a[2:5]))
    return nodes, tris


def element_stiffnesses(nodes, tris):
    model = KM.Model()
    mp = model.CreateModelPart("plate")
    for v in (KM.DISPLACEMENT, KM.ROTATION, KM.REACTION, KM.REACTION_MOMENT, KM.VOLUME_ACCELERATION):
        mp.AddNodalSolutionStepVariable(v)
    mp.ProcessInfo[KM.DOMAIN_SIZE] = 3
    for nid, x in nodes.items():
        mp.CreateNewNode(nid, *x)
    for v, r in zip(VARS, (KM.REACTION_X, KM.REACTION_Y, KM.REACTION_Z, KM.REACTION_MOMENT_X, KM.REACTION_MOMENT_Y, KM.REACTION_MOMENT_Z)):
        KM.VariableUtils().AddDof(v, r, mp)
    prop = mp.GetProperties()[1]
    prop.SetValue(KM.THICKNESS, T)
    prop.SetValue(KM.YOUNG_MODULUS, E_)
    prop.SetValue(KM.POISSON_RATIO, NU)
    prop.SetValue(KM.DENSITY, 1.0)
    prop.SetValue(KM.CONSTITUTIVE_LAW, SMA.LinearElasticPlaneStress2DLaw())
    Ks = []
    for k, t in enumerate(tris):
        e = mp.CreateNewElement("ShellThickElementCorotational3D3N", k + 1, list(t), prop)
        e.Initialize(mp.ProcessInfo)
        lhs, rhs = KM.Matrix(), KM.Vector()
        e.CalculateLocalSystem(lhs, rhs, mp.ProcessInfo)
        dofs = e.GetDofList(mp.ProcessInfo)
        order = [(d.Id(), d.GetVariable().Name()) for d in dofs]
        Ks.append((np.array(lhs), order))
    return Ks


def clip_fraction_and_segment(p, xb):
    """Area fraction of triangle p (3x2) with x > xb, and the segment of x = xb inside it."""
    x = p[:, 0]
    if x.min() >= xb:
        return 1.0, None
    if x.max() <= xb:
        return 0.0, None
    poly, seg = [], []
    for i in range(3):
        a, b = p[i], p[(i + 1) % 3]
        if a[0] >= xb:
            poly.append(a)
        if (a[0] - xb) * (b[0] - xb) < 0.0:
            q = a + (xb - a[0]) / (b[0] - a[0]) * (b - a)
            poly.append(q)
            seg.append(q)
    poly = np.array(poly)
    area = 0.5 * abs(sum(poly[i, 0] * poly[(i + 1) % len(poly), 1] - poly[(i + 1) % len(poly), 0] * poly[i, 1] for i in range(len(poly))))
    full = 0.5 * abs((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
    return area / full, (seg[0], seg[1]) if len(seg) == 2 else None


def main():
    nodes, tris = read_mdpa(MESH)
    Ks = element_stiffnesses(nodes, tris)
    ids = sorted(nodes)
    col = {nid: i for i, nid in enumerate(ids)}
    vname = [v.Name() for v in VARS]
    xs = sorted({round(x[0], 10) for x in nodes.values()})
    h = xs[1] - xs[0]
    Dm = E_ * T / (1 - NU ** 2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    Db = Dm * T ** 2 / 12.0
    Ds = 5.0 / 6.0 * E_ / (2 * (1 + NU)) * T * np.eye(2)
    beta = ALPHA / h * np.array([np.linalg.norm(Dm)] * 2 + [np.linalg.norm(Ds)] + [np.linalg.norm(Db)] * 3)
    out = []
    gauss = [0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)]
    for ratio in RATIOS:
        xb = xs[1] - ratio * h
        rows, cols, vals = [], [], []
        used = set()
        fmin = 1.0
        for (Ke, order), t in zip(Ks, tris):
            p = np.array([nodes[n][:2] for n in t])
            f, seg = clip_fraction_and_segment(p, xb)
            if f <= 0.0:
                continue
            fmin = min(fmin, f)
            g = [6 * col[nid] + vname.index(vn) for nid, vn in order]
            used.update(g)
            I, J = np.meshgrid(g, g, indexing="ij")
            rows += list(I.ravel()); cols += list(J.ravel()); vals += list((f * Ke).ravel())
            if seg is not None:
                a, b = seg
                ln = float(np.linalg.norm(b - a))
                A = np.array([[1.0, *p[k]] for k in range(3)]).T
                for s in gauss:
                    q = a + s * (b - a)
                    N = np.linalg.solve(A, np.array([1.0, *q]))
                    for c in range(6):
                        gi = [6 * col[t[k]] + c for k in range(3)]
                        for k1 in range(3):
                            for k2 in range(3):
                                rows.append(gi[k1]); cols.append(gi[k2]); vals.append(0.5 * ln * beta[c] * N[k1] * N[k2])
        n = 6 * len(ids)
        K = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        used = np.array(sorted(used))
        Kf = K[used][:, used].tocsr()
        # tip line load P (per unit width) at x = L, consistent nodal forces
        F = np.zeros(n)
        tip = sorted([nid for nid, x in nodes.items() if abs(x[0] - L) < 1e-9], key=lambda i: nodes[i][1])
        for a_, b_ in zip(tip[:-1], tip[1:]):
            ln = abs(nodes[b_][1] - nodes[a_][1])
            F[6 * col[a_] + 2] += 0.5 * P * ln
            F[6 * col[b_] + 2] += 0.5 * P * ln
        from scipy.sparse.linalg import spsolve
        u = np.zeros(n); u[used] = spsolve(Kf.tocsc(), F[used])
        Le = L - xb
        w_exact = 2 * P * Le ** 2 * (3 * Le - Le) / (E_ * T ** 3) + 2.4 * P * Le / (E_ * T)
        w_tip = float(np.mean([u[6 * col[i] + 2] for i in tip]))
        smax, smin = sc.sigma_extremes(Kf)
        d = np.abs(Kf.diagonal()); S = sp.diags(1.0 / np.sqrt(d)); B = (S @ Kf @ S).tocsr()
        bmax, bmin = sc.sigma_extremes(B)
        rec = {"d_over_h": ratio, "min_cut_fraction": fmin, "kappa": smax / smin, "kappa_scaled": bmax / bmin,
               "w_tip": w_tip, "w_exact": w_exact, "rel_err_tip": w_tip / w_exact - 1.0, "n": len(used)}
        out.append(rec)
        print("CUT", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    json.dump(out, open(os.path.join(HERE, "results", f"cut_comparison_alpha{ALPHA:g}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
