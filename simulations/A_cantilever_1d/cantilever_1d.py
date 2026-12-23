"""
1D toy for Figure 5a (flat cantilever): is Gap-SBM's larger error constant (1.7 x SBM-Taylor) intrinsic to the two
boundary treatments?  Timoshenko cantilever, linear elements with DSG (= constant) shear, clamp at the true boundary
x = 0, tip load P at x = L.  Same data as Section 5.1: E = 2e5, nu = 0, t = 1, unit width, L = 4, P = 1, alpha = 10.

Methods (the paper's equations, 1D):
  strong : mesh on [0, L], w = theta = 0 imposed at node x = 0
  taylor : mesh on [d, L], d = h/2; Nitsche terms on the surrogate point x = d: own flux (unshifted test),
           adjoint and penalty with the shifted values S u = u(d) - d u'(d) (= linear extension to x = 0)  [eq. 4.3]
  gap    : mesh on [d, L] + strip energy d * (EI k1 dk1 + kGA g1 dg1) with the first element's constant strains;
           symmetric Nitsche at x = 0 with the shifted values on both sides, flux of the first element   [eq. 4.6]
Penalty: alpha * rho / h with rho = kGA (w) and EI (theta), as in eq. (4.1).
Unknowns per node: (w, theta); curvature k = theta', shear strain g = w' - theta.
Error: relative L2 of w over [d, L] (exact quadrature of the linear interpolant vs the exact cubic).
"""
import os
import numpy as np

E, T, L, P, ALPHA = 2.0e5, 1.0, 4.0, 1.0, 10.0
EI = E * T ** 3 / 12.0
KGA = 5.0 / 6.0 * E / 2.0 * T


def w_exact(x):
    return P * (3 * L * x ** 2 - x ** 3) / (6 * EI) + P * x / KGA


def th_exact(x):
    return P * (L * x - x ** 2 / 2) / EI


def element_stiffness(h):
    """Bending (exact) + constant shear (DSG / one-point) for dofs (w1, th1, w2, th2)."""
    Bk = np.array([0.0, -1.0, 0.0, 1.0]) / h                 # curvature
    Bg = np.array([-1.0 / h, -0.5, 1.0 / h, -0.5])            # shear strain at the midpoint
    return h * (EI * np.outer(Bk, Bk) + KGA * np.outer(Bg, Bg)), Bk, Bg


def solve(method, M):
    if method == "strong":
        h = L / M; x0 = 0.0
    else:
        h = L / (M + 0.5); x0 = 0.5 * h                      # first computed node at d = h/2 (Section 5.1)
    nodes = x0 + h * np.arange(M + 1)
    n = 2 * (M + 1)
    K = np.zeros((n, n)); F = np.zeros(n)
    Ke, Bk, Bg = element_stiffness(h)
    for e in range(M):
        idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(idx, idx)] += Ke
    F[-2] = P
    idx = [0, 1, 2, 3]                                         # first element
    if method == "strong":
        free = np.arange(2, n)
        u = np.zeros(n); u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
        return nodes, u, h
    d = x0
    nrm = -1.0                                                 # outward normal at the left end
    # traction rows of the first element (constant): Q = kGA g, M = EI k
    Qrow, Mrow = KGA * Bg, EI * Bk
    # shifted (extended to x = 0) values of w and theta from the first element's linear field
    Sw = np.array([1.0 + d / h, 0.0, -d / h, 0.0])            # w(0)  = w1 - d (w2 - w1)/h
    St = np.array([0.0, 1.0 + d / h, 0.0, -d / h])            # th(0)
    Uw = np.array([1.0, 0.0, 0.0, 0.0]); Ut = np.array([0.0, 1.0, 0.0, 0.0])   # unshifted values at x = d
    if os.environ.get("TOY_C1"):                            # 2026-12-10 Change 1: DSG-consistent 2nd-order w shift
        Sw = Uw - d * (Bg + Ut) + 0.5 * d * d * Bk             # w(0) = w(d) - d (g_DSG + theta(d)) + d^2/2 theta'
    if os.environ.get("TOY_HERM"):                          # 2026-12-10 Hermite shift: w(0) = sum N_i(0) [w_i + 1/2 (0 - x_i) theta_i]
        N1, N2 = 1.0 + d / h, -d / h; x1, x2 = d, d + h
        Sw = np.array([N1, -0.5 * N1 * x1, N2, -0.5 * N2 * x2])
    pen_w, pen_t = ALPHA * KGA / h, ALPHA * EI / h
    if method == "taylor":
        Kb = (- np.outer(Uw, Qrow * nrm) - np.outer(Ut, Mrow * nrm)      # own flux, unshifted test
              - np.outer(Qrow * nrm, Sw) - np.outer(Mrow * nrm, St)      # adjoint with the shifted value
              + pen_w * np.outer(Sw, Sw) + pen_t * np.outer(St, St))
    elif method == "gap":
        Kb = (d * (EI * np.outer(Bk, Bk) + KGA * np.outer(Bg, Bg))      # strip energy (H = d)
              - np.outer(Sw, Qrow * nrm) - np.outer(St, Mrow * nrm)      # consistency at x = 0, shifted test
              - np.outer(Qrow * nrm, Sw) - np.outer(Mrow * nrm, St)      # adjoint
              + pen_w * np.outer(Sw, Sw) + pen_t * np.outer(St, St))
    elif method == "gap_nostrip":
        Kb = (- np.outer(Sw, Qrow * nrm) - np.outer(St, Mrow * nrm)
              - np.outer(Qrow * nrm, Sw) - np.outer(Mrow * nrm, St)
              + pen_w * np.outer(Sw, Sw) + pen_t * np.outer(St, St))
    K[np.ix_(idx, idx)] += Kb
    u = np.linalg.solve(K, F)
    return nodes, u, h


def l2_error(nodes, u):
    """Relative L2 error of w over [nodes[0], L] (5-point Gauss per element)."""
    g, wts = np.polynomial.legendre.leggauss(5)
    num = den = 0.0
    for e in range(len(nodes) - 1):
        a, b = nodes[e], nodes[e + 1]
        xs = 0.5 * (a + b) + 0.5 * (b - a) * g
        wh = u[2 * e] + (u[2 * e + 2] - u[2 * e]) * (xs - a) / (b - a)
        we = w_exact(xs)
        num += 0.5 * (b - a) * np.sum(wts * (wh - we) ** 2); den += 0.5 * (b - a) * np.sum(wts * we ** 2)
    return np.sqrt(num / den)


if __name__ == "__main__":
    levels = [4, 8, 16, 32, 64, 128, 256]
    res = {}
    for m in ("strong", "taylor", "gap", "gap_nostrip"):
        res[m] = []
        for M in levels:
            nodes, u, h = solve(m, M)
            res[m].append((h, l2_error(nodes, u), u[1], u[0]))
    print(f"{'M':>5} " + " ".join(f"{m:>12}" for m in res) + "   gap/taylor")
    for i, M in enumerate(levels):
        print(f"{M:5d} " + " ".join(f"{res[m][i][1]:12.4e}" for m in res) + f"   {res['gap'][i][1] / res['taylor'][i][1]:.3f}")
    print("rates (last):", {m: round(np.log2(res[m][-2][1] / res[m][-1][1]), 2) for m in res})
    # boundary values at the first node, compared with the exact solution there
    print("\nfirst-node errors (h, d = h/2):  theta_h(d) - theta(d),  w_h(d) - w(d)")
    for m in ("taylor", "gap"):
        for i in (3, 5):
            M = levels[i]; nodes, u, h = solve(m, M)
            print(f"  {m:7s} M={M:4d}  dtheta={u[1] - th_exact(nodes[0]):+.4e}  dw={u[0] - w_exact(nodes[0]):+.4e}")
