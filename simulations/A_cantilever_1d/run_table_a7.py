"""
Appendix A, Table A.7 of the paper (rows strong, taylor, gap = iGap-SBM, gap_ext = extended-field shear; t = 1 and 0.01,
columns M = 16, 64, 256). Originally a curiosity test (2026-12-04): 1D cantilever of cantilever_1d.py, Gap-SBM strip shear strain blended
between the DSG strain of the first element (locking-free) and the extended-field strain at the gap midpoint
(consistent, but locks for thin beams), with the Stenberg-type weight phi = t^2 / (t^2 + alpha_s h^2), alpha_s = 0.1
(default of the shell element):  g_strip = g_DSG + phi (g_ext(d/2) - g_DSG).
Usage: python3 run_table_a7.py
"""
import os
import numpy as np
import cantilever_1d as tb

ALPHA_S = 0.1


def solve(method, M, t):
    tb.T = t; tb.EI = tb.E * t ** 3 / 12.0; tb.KGA = 5.0 / 6.0 * tb.E / 2.0 * t
    if method in ("strong", "taylor", "gap"):
        return tb.solve(method, M)
    h = tb.L / (M + 0.5); d = 0.5 * h
    nodes = d + h * np.arange(M + 1); n = 2 * (M + 1)
    K = np.zeros((n, n)); F = np.zeros(n)
    Ke, Bk, Bg = tb.element_stiffness(h)
    for e in range(M):
        idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(idx, idx)] += Ke
    F[-2] = tb.P
    # extended-field shear strain at the gap midpoint x = d/2: w' - theta(d/2), theta(d/2) = th1 - (d/2)(th2 - th1)/h
    Bg_ext = np.array([-1.0 / h, -(1.0 + 0.5 * d / h), 1.0 / h, 0.5 * d / h])
    phi = {"gap_ext": 1.0, "gap_blend": t ** 2 / (t ** 2 + ALPHA_S * h ** 2)}[method]
    Bs = Bg + phi * (Bg_ext - Bg)
    nrm = -1.0
    Qrow, Mrow = tb.KGA * Bg, tb.EI * Bk
    Sw = np.array([1.0 + d / h, 0.0, -d / h, 0.0]); St = np.array([0.0, 1.0 + d / h, 0.0, -d / h])
    if os.environ.get("TOY_C1"):   # 2026-12-10: second-order deflection shift, as in cantilever_1d.py
        Sw = np.array([1.0, 0.0, 0.0, 0.0]) - d * (Bg + np.array([0.0, 1.0, 0.0, 0.0])) + 0.5 * d * d * Bk
    pen_w, pen_t = tb.ALPHA * tb.KGA / h, tb.ALPHA * tb.EI / h
    Kb = (d * (tb.EI * np.outer(Bk, Bk) + tb.KGA * np.outer(Bs, Bs))
          - np.outer(Sw, Qrow * nrm) - np.outer(St, Mrow * nrm)
          - np.outer(Qrow * nrm, Sw) - np.outer(Mrow * nrm, St)
          + pen_w * np.outer(Sw, Sw) + pen_t * np.outer(St, St))
    K[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])] += Kb
    return nodes, np.linalg.solve(K, F), h


if __name__ == "__main__":
    levels = [16, 64, 256, 1024]
    meths = ("strong", "taylor", "gap", "gap_ext", "gap_blend")
    for t in (1.0, 0.1, 0.01, 0.001):
        print(f"t = {t:g}   (relative L2 of w;  gap*/taylor in brackets)")
        for m in meths:
            errs = []
            for M in levels:
                nodes, u, h = solve(m, M, t)
                errs.append(tb.l2_error(nodes, u))
            tay = [tb.l2_error(*solve("taylor", M, t)[:2]) for M in levels]
            print(f"  {m:10s} " + "  ".join(f"{e:.3e} [{e / ty:5.2f}]" for e, ty in zip(errs, tay)))
