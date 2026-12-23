"""
General-thickness exact solution + L2 error for the cantilever plate benchmark
(fixed at X=0, tip point load P=1 at X=L=4, LINE_LOAD modulus=1). Derived and
verified exact at t=1 against the reference deltas (delta_EB=0.00128, delta_T=0.00132).
Manually replicates GI_GAUSS_2 (edge-midpoint, weight=area/3) integration directly
from each triangle's reference-config vertices.
"""
import numpy as np
import KratosMultiphysics

E = 200000.0
L = 4.0
P = 1.0
_GP = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]


def exact_w(x, t):
    w_bending = 2.0 * P * x * x * (3.0 * L - x) / (E * t**3)
    w_shear = 2.4 * P * x / (E * t)
    return w_bending + w_shear


def compute_l2(model_part, t, check_active=True):
    total_sq = 0.0
    total_area = 0.0
    for elem in model_part.Elements:
        if check_active and not elem.Is(KratosMultiphysics.ACTIVE):
            continue
        geom = elem.GetGeometry()
        x0 = [n.X0 for n in geom]
        y0 = [n.Y0 for n in geom]
        area = 0.5 * abs((x0[1] - x0[0]) * (y0[2] - y0[0]) - (x0[2] - x0[0]) * (y0[1] - y0[0]))
        disps = [n.GetSolutionStepValue(KratosMultiphysics.DISPLACEMENT) for n in geom]
        for (l1, l2, l3) in _GP:
            w = area / 3.0
            x_gauss = l1 * x0[0] + l2 * x0[1] + l3 * x0[2]
            uz_gauss = l1 * disps[0][2] + l2 * disps[1][2] + l3 * disps[2][2]
            uz_exact = exact_w(x_gauss, t)
            total_sq += w * (uz_gauss - uz_exact) ** 2
            total_area += w
    return np.sqrt(total_sq)
