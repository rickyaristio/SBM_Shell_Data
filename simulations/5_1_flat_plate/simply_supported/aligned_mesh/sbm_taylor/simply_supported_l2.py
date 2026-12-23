"""
L2 error for the simply-supported (via half-span + symmetry) flat-plate benchmark.
Half-span domain [0,4]; x=0 = true simple support (surrogate/SBM boundary or true
mesh boundary for body-fitted); x=4 = symmetry plane with half load 0.5.
Exact solution generalizes ComputeDisplacementExactSolutionSimplySupported (gauss_point_error_process.h,
hardcoded for t=1) to arbitrary thickness the same way cantilever_l2.py's exact_w(x,t) generalizes its
own t=1 formula: bending ~1/t^3, shear ~1/t (Timoshenko beam, E=200000, nu=0, kappa=5/6).
w(x,t) = x*(48-x*x)/(200000*t**3) + 1.2*x/(200000*t); reduces to the exact t=1 formula at t=1.
Midspan (x=4) reference at t=1: 0.000664.
"""
import numpy as np
import KratosMultiphysics

_GP = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]


def exact_w_ss(x, t=1.0):
    return x * (48.0 - x * x) / (200000.0 * t**3) + 1.2 * x / (200000.0 * t)


def compute_l2_ss(model_part, t=1.0, check_active=True):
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
            uz_exact = exact_w_ss(x_gauss, t)
            total_sq += w * (uz_gauss - uz_exact) ** 2
            total_area += w
    return np.sqrt(total_sq)
