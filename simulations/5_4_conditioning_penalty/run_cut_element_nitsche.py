"""
Small-cut comparison with a consistent Nitsche method (Section 5.4). Self-contained flat Reissner-Mindlin triangle (membrane +
bending + displacement-based shear + Allman-type drilling, t = 1 so that shear locking plays no role), same background mesh and
boundary positions as the SBM boundary-position study (flat cantilever, level 4). Elements with a part in x > x_b are kept; the
stiffness of a cut element is integrated exactly over its part inside the domain. The clamping on the cut line x = x_b is imposed
either by Nitsche's method (symmetric, flux from the same strain operator) or by a penalty, with beta = alpha rho / h and the
block scaling of the SBM penalty. No stabilization of small cuts.
Usage: python3 run_cut_element_nitsche.py <nitsche|penalty> <alpha>  ->  results/cut_<mode>_alpha<alpha>.json
"""
import json
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, spsolve

import condition_number_hook as sc
from run_cut_element_comparison import read_mdpa, MESH, RATIOS

E_, NU, T, L, P = 200000.0, 0.0, 1.0, 4.0, 1.0
MODE, ALPHA = sys.argv[1], float(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
Dm = E_ * T / (1 - NU ** 2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
Db = Dm * T ** 2 / 12.0
G = E_ / (2 * (1 + NU))
Ds = 5.0 / 6.0 * G * T * np.eye(2)
D = np.zeros((9, 9)); D[0:3, 0:3] = Dm; D[3:6, 3:6] = Db; D[6:8, 6:8] = Ds; D[8, 8] = G * T     # last row: drilling
TRI3 = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]


def shape(p):
    A = np.array([[1.0, *p[k]] for k in range(3)])
    C = np.linalg.inv(A)                    # N_i(x, y) = C[0, i] + C[1, i] x + C[2, i] y
    return C


def Bmat(C, x, y):
    N = C[0] + C[1] * x + C[2] * y
    b, c = C[1], C[2]
    B = np.zeros((9, 18))
    for i in range(3):
        u, v, w, tx, ty, tz = (6 * i + k for k in range(6))
        B[0, u] = b[i]; B[1, v] = c[i]; B[2, u] = c[i]; B[2, v] = b[i]
        B[3, ty] = b[i]; B[4, tx] = -c[i]; B[5, ty] = c[i]; B[5, tx] = -b[i]
        B[6, w] = b[i]; B[6, ty] = N[i]; B[7, w] = c[i]; B[7, tx] = -N[i]
        B[8, u] = -0.5 * c[i]; B[8, v] = 0.5 * b[i]; B[8, tz] = -N[i]
    return B, N


def tri_area(q):
    return 0.5 * abs((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1]))


def clip(p, xb):
    """Polygon of triangle p with x >= xb, and the segment on x = xb."""
    poly, seg = [], []
    for i in range(3):
        a, b = p[i], p[(i + 1) % 3]
        if a[0] >= xb:
            poly.append(a)
        if (a[0] - xb) * (b[0] - xb) < 0.0:
            q = a + (xb - a[0]) / (b[0] - a[0]) * (b - a)
            poly.append(q); seg.append(q)
    return np.array(poly), (seg if len(seg) == 2 else None)


def main():
    nodes, tris = read_mdpa(MESH)
    ids = sorted(nodes); col = {nid: i for i, nid in enumerate(ids)}
    xs = sorted({round(x[0], 10) for x in nodes.values()}); h = xs[1] - xs[0]
    beta = ALPHA / h * np.array([np.linalg.norm(Dm)] * 2 + [np.linalg.norm(Ds)] + [np.linalg.norm(Db)] * 2)
    beta_drill = ALPHA / h * np.linalg.norm(Db)
    n_out = np.array([-1.0, 0.0])
    gl = [0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)]
    out = []
    for ratio in (RATIOS + [1e-4] if not os.environ.get("CUT_NEG") else [0.1, 0.05, 0.02]):
        xb = xs[1] - ratio * h
        rows, cols, vals, used = [], [], [], set()
        fmin = 1.0
        for t in tris:
            p = np.array([nodes[k][:2] for k in t])
            if p[:, 0].max() <= xb:
                continue
            C = shape(p)
            g = [6 * col[t[k]] + j for k in range(3) for j in range(6)]
            used.update(g)
            poly, seg = clip(p, xb) if p[:, 0].min() < xb else (p, None)
            fmin = min(fmin, tri_area(poly) / tri_area(p) if len(poly) == 3 else
                       sum(tri_area(np.array([poly[0], poly[k], poly[k + 1]])) for k in range(1, len(poly) - 1)) / tri_area(p))
            Ke = np.zeros((18, 18))
            for k in range(1, len(poly) - 1):                                # fan triangulation of the inside part
                q = np.array([poly[0], poly[k], poly[k + 1]]); a = tri_area(q)
                for l1, l2, l3 in TRI3:
                    x, y = l1 * q[0] + l2 * q[1] + l3 * q[2]
                    B, _ = Bmat(C, x, y)
                    Ke += a / 3.0 * B.T @ D @ B
            if seg is not None:
                a, b = seg; ln = float(np.linalg.norm(b - a))
                for s in gl:
                    x, y = a + s * (b - a)
                    B, N = Bmat(C, x, y)
                    sig = D[:8, :8] @ B[:8]                                   # generalized stresses (8 x 18)
                    nx, ny = n_out
                    Tq = np.vstack([nx * sig[0] + ny * sig[2], nx * sig[2] + ny * sig[1], nx * sig[6] + ny * sig[7],
                                    nx * sig[3] + ny * sig[5], nx * sig[5] + ny * sig[4]])   # t_x, t_y, q, (m n)_x, (m n)_y
                    U = np.zeros((5, 18)); Ud = np.zeros(18)
                    for i in range(3):
                        U[0, 6 * i] = N[i]; U[1, 6 * i + 1] = N[i]; U[2, 6 * i + 2] = N[i]
                        U[3, 6 * i + 4] = N[i]; U[4, 6 * i + 3] = -N[i]           # phi = (theta_y, -theta_x)
                        Ud[6 * i + 5] = N[i]
                    wq = 0.5 * ln
                    Ke += wq * (U.T @ np.diag(beta) @ U + beta_drill * np.outer(Ud, Ud))
                    if MODE == "nitsche":
                        Ke -= wq * (U.T @ Tq + Tq.T @ U)
            I, J = np.meshgrid(g, g, indexing="ij")
            rows += list(I.ravel()); cols += list(J.ravel()); vals += list(Ke.ravel())
        n = 6 * len(ids)
        K = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        used = np.array(sorted(used)); Kf = K[used][:, used].tocsc()
        F = np.zeros(n)
        tip = sorted([k for k, x in nodes.items() if abs(x[0] - L) < 1e-9], key=lambda k: nodes[k][1])
        for a_, b_ in zip(tip[:-1], tip[1:]):
            ln = abs(nodes[b_][1] - nodes[a_][1]); F[6 * col[a_] + 2] += 0.5 * P * ln; F[6 * col[b_] + 2] += 0.5 * P * ln
        u = np.zeros(n); u[used] = spsolve(Kf, F[used])
        Le = L - xb
        w_exact = 2 * P * Le ** 3 * 2 / (E_ * T ** 3) + 2.4 * P * Le / (E_ * T)
        w_tip = float(np.mean([u[6 * col[k] + 2] for k in tip]))
        lam = eigsh(Kf, k=3, sigma=0.0, which="LM", return_eigenvectors=False, tol=1e-8)
        neg = {}
        if os.environ.get("CUT_NEG"):
            for sg in (-1e4,):
                neg[str(sg)] = float(eigsh(Kf, k=1, sigma=sg, which="LM", return_eigenvectors=False, tol=1e-6)[0])
        smax, smin = sc.sigma_extremes(Kf.tocsr())
        dg = np.abs(Kf.diagonal()); S = sp.diags(1.0 / np.sqrt(dg)); B_ = (S @ Kf @ S).tocsr()
        bmax, bmin = sc.sigma_extremes(B_)
        rec = {"d_over_h": ratio, "min_cut_fraction": fmin, "rel_err_tip": w_tip / w_exact - 1.0, "min_eig": float(min(lam)),
               "kappa": smax / smin, "kappa_scaled": bmax / bmin, "nearest_to_negative_shifts": neg}
        out.append(rec)
        print(MODE, ALPHA, {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    json.dump(out, open(os.path.join(HERE, "results", f"cut_{MODE}_alpha{ALPHA:g}{'_neg2' if os.environ.get('CUT_NEG') else ''}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
