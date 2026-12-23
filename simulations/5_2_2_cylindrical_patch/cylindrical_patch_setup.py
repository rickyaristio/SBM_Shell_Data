"""
Verification test B (2026-10-02): curved shell with an arbitrarily cut boundary.

A circular patch of radius RHO in arc-length coordinates (s, y) on a cylinder of radius R_CYL (axis along y),
point(s, y) = (R sin(s/R), y, R (cos(s/R) - 1)), clamped or simply supported (all rotations free) along its rim,
under self-weight. The cylinder is developable, so RHO - sqrt(s^2 + y^2) is the exact signed distance along the
surface and the closest-point directions map exactly to tangent vectors. Meshes are the circular-plate meshes
(../5_2_1_circular_plate/circular_plate_setup.py) mapped onto the cylinder: structured background mesh cut
arbitrarily by the rim (SBM), concentric-ring disk mesh (body-fitted). No closed-form solution: the reference
is Strong conforming at level REF_LEVEL.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "5_2_1_circular_plate"))
import circular_plate_setup as cc      # noqa: E402

R_CYL = float(os.environ.get("PATCH_RC", 2.0))   # PATCH_RC (2026-12-11): curvature study, default 2
RHO = 1.0                       # = cc.R
E, NU, Q, T = 200000.0, 0.3, 1.0, float(os.environ.get("PATCH_T", 0.05))   # PATCH_T: thin-shell study (2026-12-09)
TTAG = ("" if T == 0.05 else f"_t{T:g}") + ("" if R_CYL == 2.0 else f"_rc{R_CYL:g}")   # result/reference suffix for non-default thickness
LEVELS = range(6)
REF_LEVEL = int(os.environ.get("PATCH_REF_LEVEL", 6))   # 2026-12-09: finer reference for the thin study
REFTAG = "" if REF_LEVEL == 6 else f"_ref{REF_LEVEL}"
MESHTAG = "" if R_CYL == 2.0 else f"_rc{R_CYL:g}"   # 2026-12-11: meshes depend on R_CYL (earlier rc20 runs reused R=2 meshes)


def to_3d(s, y):
    phi = s / R_CYL
    return (R_CYL * math.sin(phi), y, R_CYL * (math.cos(phi) - 1.0))


def to_param(x, y, z):
    phi = math.atan2(x, z + R_CYL)
    return R_CYL * phi, y


def tangent_outward(s, y):
    """Outward closest-point direction on the surface (unit tangent), at parameter point (s, y)."""
    r = math.hypot(s, y)
    if r == 0.0:
        return (0.0, 0.0, 0.0)
    phi = s / R_CYL
    e_s = (math.cos(phi), 0.0, -math.sin(phi))
    return tuple((s / r) * e_s[k] + (y / r) * (1.0 if k == 1 else 0.0) for k in range(3))


def generate_all(levels=None):
    for lvl in (levels if levels is not None else list(LEVELS) + [REF_LEVEL]):
        if lvl <= max(LEVELS):
            nodes, tris, h = cc.background_mesh(lvl)
            cc._write_mdpa(os.path.join(HERE, f"patch_sbm_{lvl}{MESHTAG}.mdpa"), [to_3d(*p) for p in nodes], tris,
                           "ShellThickCorotationalShiftedBoundaryElement3D3N")
        dn, dt, dh, rim = cc.disk_mesh(lvl)
        cc._write_mdpa(os.path.join(HERE, f"patch_fitted_{lvl}{MESHTAG}.mdpa"), [to_3d(*p) for p in dn], dt,
                       "ShellThickElementCorotational3D3N", boundary_nodes=rim)
        print(f"level {lvl}: written")


if __name__ == "__main__":
    generate_all()
