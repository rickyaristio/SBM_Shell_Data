"""
Immersed spherical cap (doubly curved, non-developable). Sphere of radius R_S, centre (0, 0, -R_S), apex at the origin. The cap is
the set of points whose angle to the tilted axis A_AX is at most ALPHA = RHO / R_S, i.e. the part of the sphere cut off by a plane
tilted by TILT; its boundary is a circle on the sphere, so the geodesic distance to it is exact:
    phi(p) = R_S (ALPHA - theta),  theta = angle(p - c, A_AX),
and the outward direction is the meridian tangent e_theta. SBM: structured grid on [-A_BOX, A_BOX]^2 projected onto the sphere
(z = sqrt(R_S^2 - x^2 - y^2) - R_S). Body-fitted: ring disk mesh in geodesic polar coordinates of the cap, mapped onto the sphere.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "5_2_1_circular_plate"))
import circular_plate_setup as cc      # noqa: E402

R_S, RHO = 2.0, 1.0
ALPHA = RHO / R_S
TILT = math.radians(10.0)
E, NU, Q, T = 200000.0, 0.3, 1.0, 0.05
A_BOX = 1.3
CEN = np.array([0.0, 0.0, -R_S])
_k = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)                       # tilt about the (1, 1, 0) direction
A_AX = np.array([0.0, 0.0, 1.0]) * math.cos(TILT) + np.cross(_k, [0.0, 0.0, 1.0]) * math.sin(TILT)
# frame of the cap: e3 = axis
_e1 = np.cross([0.0, 1.0, 0.0], A_AX); _e1 /= np.linalg.norm(_e1)
_e2 = np.cross(A_AX, _e1)
FRAME = np.array([_e1, _e2, A_AX])                                   # rows: e1, e2, e3


def theta_phi(p):
    v = (np.asarray(p) - CEN) / R_S
    th = math.acos(max(-1.0, min(1.0, float(v @ A_AX))))
    ph = math.atan2(float(v @ _e2), float(v @ _e1))
    return th, ph


def level_set(p):
    """Signed geodesic distance to the cap boundary (> 0 inside) and the outward unit tangent e_theta."""
    v = (np.asarray(p) - CEN) / R_S
    c = float(v @ A_AX)
    th = math.acos(max(-1.0, min(1.0, c)))
    s = math.sin(th)
    e_th = (v * c - A_AX) / s if s > 1e-14 else np.zeros(3)
    return R_S * (ALPHA - th), e_th


def chart(p):
    """Azimuthal equidistant chart of the cap: (R theta cos phi, R theta sin phi)."""
    th, ph = theta_phi(p)
    return R_S * th * math.cos(ph), R_S * th * math.sin(ph)


def from_chart(r, ph):
    th = r / R_S
    v = math.sin(th) * math.cos(ph) * _e1 + math.sin(th) * math.sin(ph) * _e2 + math.cos(th) * A_AX
    return tuple(CEN + R_S * v)


def sbm_mesh(level):
    m = 8 * 2 ** level
    xs = np.linspace(-A_BOX, A_BOX, m + 1)
    nodes = [(x, y, math.sqrt(R_S ** 2 - x * x - y * y) - R_S) for y in xs for x in xs]
    nid = lambda i, j: j * (m + 1) + i
    tris = []
    for j in range(m):
        for i in range(m):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            # local node order starts at the right-angle vertex, so that the mesh is point-symmetric including the
            # node order (the DSG3 shear depends on it; 2026-12-03)
            tris += [(b, c, a), (d, a, c)]
    return nodes, tris, 2.0 * A_BOX / m


def fitted_mesh(level):
    dn, dt, dh, rim = cc.disk_mesh(level)                            # unit disk, rim nodes at r = 1 = RHO
    nodes = [from_chart(math.hypot(x, y) * RHO, math.atan2(y, x)) for x, y in dn]
    return nodes, dt, dh * RHO, rim


def generate(levels_sbm, levels_fit):
    for l in levels_sbm:
        nodes, tris, h = sbm_mesh(l)
        cc._write_mdpa(os.path.join(HERE, "meshes", f"sbm_{l}.mdpa"), nodes, tris, "ShellThickCorotationalShiftedBoundaryElement3D3N")
        phis = np.array([level_set(p)[0] for p in nodes])
        act = np.all(phis[np.array(tris)] > 0, axis=1)
        print(f"sbm level {l}: h={h:.5f}, active {act.sum()} of {len(tris)}, min|phi|/h={np.abs(phis).min() / h:.2e}", flush=True)
    for l in levels_fit:
        nodes, tris, h, rim = fitted_mesh(l)
        cc._write_mdpa(os.path.join(HERE, "meshes", f"fitted_{l}.mdpa"), nodes, tris, "ShellThickElementCorotational3D3N",
                       boundary_nodes=rim)
        print(f"fitted level {l}: h={h:.5f}, {len(tris)} triangles", flush=True)


if __name__ == "__main__":
    generate(range(0, 6), range(0, 7))
