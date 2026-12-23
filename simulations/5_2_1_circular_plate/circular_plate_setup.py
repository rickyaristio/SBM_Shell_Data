"""
Immersed circular plate (2026-10-02): a genuinely immersed SBM test. A clamped or simply supported
circular plate of radius R under uniform pressure q, computed on a structured background mesh that the
circle cuts at arbitrary distances (d/h varies continuously along the rim, n != n~, j_e != 1).

Exact Reissner--Mindlin solution (axisymmetric; kappa = 5/6, D = E t^3 / (12 (1 - nu^2))):
  clamped:          w(r) = q (R^2 - r^2)^2 / (64 D)                                + q (R^2 - r^2) / (4 kappa G t)
  simply supported: w(r) = q (R^2 - r^2) ((5 + nu) R^2 / (1 + nu) - r^2) / (64 D) + q (R^2 - r^2) / (4 kappa G t)
For the axisymmetric load the twisting moment and the tangential rotation vanish, so hard and soft simple
support coincide; the rim rotation is free (m_rr = 0).
"""
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

R = 1.0
E = 200000.0
NU = 0.3
Q = 1.0
KAPPA = 5.0 / 6.0
A_BOX = 1.1                     # background mesh covers [-A_BOX, A_BOX]^2
LEVELS = range(6)               # background: M = 8 * 2^l cells per side; fitted: K = 4 * 2^l rings


def rotation_matrix():
    """CIRCLE_ROT="ax,ay,az" (degrees): rigid rotation Q = Rz Ry Rx of the whole problem (identity if unset)."""
    spec = os.environ.get("CIRCLE_ROT")
    if not spec:
        return np.eye(3)
    ax, ay, az = (math.radians(float(v)) for v in spec.split(","))
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def exact_w(r, t, bc):
    D = E * t**3 / (12.0 * (1.0 - NU**2))
    G = E / (2.0 * (1.0 + NU))
    shear = Q * (R**2 - r**2) / (4.0 * KAPPA * G * t)
    if bc == "clamped":
        bend = Q * (R**2 - r**2) ** 2 / (64.0 * D)       # (bc "ss" and "ss0" share the simply supported solution)
    else:
        bend = Q * (R**2 - r**2) * ((5.0 + NU) * R**2 / (1.0 + NU) - r**2) / (64.0 * D)
    return bend + shear          # deflection magnitude (load acts in -z, so u_z = -w)


# ------------------------------------------------------------------ meshes
def _write_mdpa(path, nodes, tris, element_name, boundary_nodes=()):
    lines = ["Begin ModelPartData", "End ModelPartData", "", "Begin Properties 0", "End Properties", "",
             "Begin Nodes"]
    lines += [f"{i + 1:8d} {p[0]:.14f} {p[1]:.14f} {(p[2] if len(p) > 2 else 0.0):.14f}" for i, p in enumerate(nodes)]
    lines += ["End Nodes", "", f"Begin Elements {element_name}"]
    lines += [f"{e + 1:8d} 0 {a + 1} {b + 1} {c + 1}" for e, (a, b, c) in enumerate(tris)]
    lines += ["End Elements", "",
              "Begin SubModelPart Parts_Solid_Structure", "    Begin SubModelPartNodes"]
    lines += [f"{i + 1:8d}" for i in range(len(nodes))]
    lines += ["    End SubModelPartNodes", "    Begin SubModelPartElements"]
    lines += [f"{e + 1:8d}" for e in range(len(tris))]
    lines += ["    End SubModelPartElements", "End SubModelPart", ""]
    if boundary_nodes:
        lines += ["Begin SubModelPart Rim", "    Begin SubModelPartNodes"]
        lines += [f"{i + 1:8d}" for i in boundary_nodes]
        lines += ["    End SubModelPartNodes", "End SubModelPart", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def background_mesh(level):
    """Structured square [-A_BOX, A_BOX]^2, M x M cells, each split by the same diagonal."""
    m = 8 * 2 ** level
    xs = np.linspace(-A_BOX, A_BOX, m + 1)
    nodes = [(x, y) for y in xs for x in xs]
    nid = lambda i, j: j * (m + 1) + i
    tris = []
    for j in range(m):
        for i in range(m):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            # local node order starts at the right-angle vertex, so that the mesh is point-symmetric including the
            # node order (the DSG3 shear depends on it; 2026-12-03)
            tris += [(b, c, a), (d, a, c)]
    return nodes, tris, 2.0 * A_BOX / m


def disk_mesh(level):
    """Body-fitted disk: centre + K concentric rings with 6k equally spaced nodes on ring k."""
    k_rings = 4 * 2 ** level
    nodes, rings = [(0.0, 0.0)], [[0]]
    for k in range(1, k_rings + 1):
        r = R * k / k_rings
        n = 6 * k
        ids = []
        for i in range(n):
            phi = 2.0 * math.pi * i / n
            ids.append(len(nodes))
            nodes.append((r * math.cos(phi), r * math.sin(phi)))
        rings.append(ids)
    tris = []
    for k in range(1, k_rings + 1):
        inner, outer = rings[k - 1], rings[k]
        if k == 1:
            for i in range(6):
                tris.append((0, outer[i], outer[(i + 1) % 6]))
            continue
        ni, no = len(inner), len(outer)
        i = o = 0
        while i < ni or o < no:                 # merge the two rings by angle
            ang_i = 2.0 * math.pi * (i + 1) / ni
            ang_o = 2.0 * math.pi * (o + 1) / no
            if o < no and (i >= ni or ang_o <= ang_i):
                tris.append((inner[i % ni], outer[o % no], outer[(o + 1) % no]))
                o += 1
            else:
                tris.append((inner[i % ni], outer[o % no], inner[(i + 1) % ni]))
                i += 1
    return nodes, tris, R / k_rings, rings[-1]


def generate_all():
    for lvl in LEVELS:
        nodes, tris, h = background_mesh(lvl)
        _write_mdpa(os.path.join(HERE, f"circle_sbm_{lvl}.mdpa"), nodes, tris,
                    "ShellThickCorotationalShiftedBoundaryElement3D3N")
        dn, dt, dh, rim = disk_mesh(lvl)
        _write_mdpa(os.path.join(HERE, f"circle_fitted_{lvl}.mdpa"), dn, dt,
                    "ShellThickElementCorotational3D3N", boundary_nodes=rim)
        print(f"level {lvl}: background {len(tris)} triangles (h={h:.5f}), disk {len(dt)} triangles (h~{dh:.5f})")


# ------------------------------------------------------------------ error
_GP = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]


def l2_error_w(model_part, t, bc, active_only, rot=None):
    """L2 error of the normal deflection over the computed elements (ACTIVE ones for SBM), edge-midpoint
    rule, in plate-local coordinates (rot = rigid rotation applied to the problem, identity if None)."""
    import KratosMultiphysics as KM
    qt = np.eye(3) if rot is None else rot.T
    tot = 0.0
    for e in model_part.Elements:
        if active_only and not e.Is(KM.ACTIVE):
            continue
        g = e.GetGeometry()
        xl = [qt @ np.array([n.X0, n.Y0, n.Z0]) for n in g]
        ul = [(qt @ np.array(list(n.GetSolutionStepValue(KM.DISPLACEMENT))))[2] for n in g]
        area = 0.5 * abs((xl[1][0] - xl[0][0]) * (xl[2][1] - xl[0][1]) - (xl[2][0] - xl[0][0]) * (xl[1][1] - xl[0][1]))
        for (a, b, c) in _GP:
            p = a * xl[0] + b * xl[1] + c * xl[2]
            r = math.hypot(p[0], p[1])
            tot += area / 3.0 * (a * ul[0] + b * ul[1] + c * ul[2] + exact_w(r, t, bc)) ** 2
    return math.sqrt(tot)


if __name__ == "__main__":
    generate_all()
