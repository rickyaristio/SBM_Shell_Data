"""
Showcase: trimmed cylindrical panel with cutouts of different shapes. All trimming curves are given in the arc-length
parameter space (s, y) of a cylinder of radius R_CYL (axis along y); the cylinder is developable, so the signed distance
in (s, y) is the exact distance along the surface. phi > 0 inside the trimmed panel. A rigid shift (ds, dy) of the trimming
curves gives a different cut configuration of the same background mesh.
"""
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "5_2_1_circular_plate"))
import circular_plate_setup as cc      # noqa: E402

R_CYL = 2.0
E, NU, Q = 200000.0, 0.3, 1.0
T = float(os.environ.get("SHOWCASE_THICK", "0.05"))
OUTER = dict(c=(0.0, 0.0), a=0.95, b=0.70, r=0.20, ang=math.radians(12.0))
HOLES = [("circle", dict(c=(-0.50, 0.30), r=0.16)),
         ("circle", dict(c=(0.42, -0.30), r=0.11)),
         ("capsule", dict(p=(-0.35, -0.33), q=(-0.05, -0.18), r=0.07)),
         ("rrect", dict(c=(0.40, 0.27), a=0.13, b=0.09, r=0.04, ang=math.radians(30.0)))]


def to_3d(s, y):
    a = s / R_CYL
    return (R_CYL * math.sin(a), y, R_CYL * (math.cos(a) - 1.0))


def to_param(x, y, z):
    return R_CYL * math.atan2(x, z + R_CYL), y


def tangent(s, ds, dy):
    a = s / R_CYL
    return (ds * math.cos(a), dy, -ds * math.sin(a))


def _rot(v, ang):
    c, n = math.cos(ang), math.sin(ang)
    return (c * v[0] + n * v[1], -n * v[0] + c * v[1])       # into the shape frame


def _unrot(v, ang):
    c, n = math.cos(ang), math.sin(ang)
    return (c * v[0] - n * v[1], n * v[0] + c * v[1])


def sd_rrect(p, g):
    """Signed distance (< 0 inside) and gradient of a rotated rounded rectangle."""
    x, y = _rot((p[0] - g["c"][0], p[1] - g["c"][1]), g["ang"])
    sx, sy = math.copysign(1.0, x), math.copysign(1.0, y)
    qx, qy = abs(x) - (g["a"] - g["r"]), abs(y) - (g["b"] - g["r"])
    if qx > 0.0 and qy > 0.0:
        L = math.hypot(qx, qy)
        d, gr = L - g["r"], (sx * qx / L, sy * qy / L)
    elif qx > qy:
        d, gr = qx - g["r"], (sx, 0.0)
    else:
        d, gr = qy - g["r"], (0.0, sy)
    return d, _unrot(gr, g["ang"])


def sd_circle(p, g):
    dx, dy = p[0] - g["c"][0], p[1] - g["c"][1]
    L = math.hypot(dx, dy)
    return L - g["r"], (dx / L, dy / L) if L > 0 else (1.0, 0.0)


def sd_capsule(p, g):
    a, b = np.array(g["p"]), np.array(g["q"])
    pa, ba = np.array(p) - a, b - a
    h = min(1.0, max(0.0, float(pa @ ba) / float(ba @ ba)))
    v = pa - h * ba
    L = float(np.hypot(*v))
    return L - g["r"], tuple(v / L) if L > 0 else (1.0, 0.0)


SD = {"circle": sd_circle, "capsule": sd_capsule, "rrect": sd_rrect}


def phi(s, y, shift=(0.0, 0.0)):
    """Level set (> 0 in the panel) and unit direction towards the closest trimming curve."""
    p = (s - shift[0], y - shift[1])
    d, g = sd_rrect(p, OUTER)
    best, grad = -d, g                                        # outward through the outer curve
    for kind, h in HOLES:
        dh, gh = SD[kind](p, h)
        if dh < best:
            best, grad = dh, (-gh[0], -gh[1])                 # towards the hole
    return best, grad


def closest_curve(s, y, shift=(0.0, 0.0)):
    """Index of the closest trimming curve: 0 = outer contour, k >= 1 = hole k (2026-12-07, clamped/free case)."""
    p = (s - shift[0], y - shift[1])
    best, k = abs(sd_rrect(p, OUTER)[0]), 0
    for i, (kind, h) in enumerate(HOLES):
        d = abs(SD[kind](p, h)[0])
        if d < best:
            best, k = d, i + 1
    return k


def trim_polygons(spacing):
    """Polygons of the trimming curves (outer first) with roughly the given point spacing."""
    def arc(c, r, a0, a1):
        n = max(int(abs(a1 - a0) * r / spacing), 2)
        return [(c[0] + r * math.cos(a0 + (a1 - a0) * i / n), c[1] + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n)]

    def seg(p, q):
        n = max(int(math.dist(p, q) / spacing), 1)
        return [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n) for i in range(n)]

    def rrect(g):
        A, B, r, pts = g["a"] - g["r"], g["b"] - g["r"], g["r"], []
        cs = [(A, B, 0.0), (-A, B, math.pi / 2), (-A, -B, math.pi), (A, -B, 1.5 * math.pi)]
        for k, (x, y, a) in enumerate(cs):
            pts += arc((x, y), r, a, a + math.pi / 2)
            nx, ny, _ = cs[(k + 1) % 4]
            e0 = (x + r * math.cos(a + math.pi / 2), y + r * math.sin(a + math.pi / 2))
            na = cs[(k + 1) % 4][2]
            e1 = (nx + r * math.cos(na), ny + r * math.sin(na))
            pts += seg(e0, e1)
        out = []
        for p in pts:
            v = _unrot(p, g["ang"])
            out.append((v[0] + g["c"][0], v[1] + g["c"][1]))
        return out

    polys = [rrect(OUTER)]
    for kind, h in HOLES:
        if kind == "circle":
            polys.append(arc(h["c"], h["r"], 0.0, 2.0 * math.pi))
        elif kind == "rrect":
            polys.append(rrect(h))
        else:
            p, q, r = h["p"], h["q"], h["r"]
            a = math.atan2(q[1] - p[1], q[0] - p[0])
            n = (math.cos(a + math.pi / 2), math.sin(a + math.pi / 2))
            polys.append(arc(q, r, a - math.pi / 2, a + math.pi / 2)
                         + seg((q[0] + r * n[0], q[1] + r * n[1]), (p[0] + r * n[0], p[1] + r * n[1]))
                         + arc(p, r, a + math.pi / 2, a + 1.5 * math.pi)
                         + seg((p[0] - r * n[0], p[1] - r * n[1]), (q[0] - r * n[0], q[1] - r * n[1])))
    return polys


def fitted_mesh(level):
    """Body-fitted triangles with gmsh, on the (s, y) plane; returns nodes, tris, boundary node indices, h."""
    h = 0.25 / 2 ** level
    geo = os.path.join(HERE, "meshes", f"fitted_{level}.geo")
    msh = geo[:-3] + "msh"
    pid, lid, loops, phys = 0, 0, [], []
    out = []
    for poly in trim_polygons(h / 2.0):
        ids = []
        for s, y in poly:
            pid += 1
            ids.append(pid)
            out.append(f"Point({pid}) = {{{s:.12f}, {y:.12f}, 0, {h}}};")
        ls = []
        for a, b in zip(ids, ids[1:] + ids[:1]):
            lid += 1
            ls.append(lid)
            out.append(f"Line({lid}) = {{{a}, {b}}};")
        lid += 1
        out.append(f"Line Loop({lid}) = {{{','.join(map(str, ls))}}};")
        loops.append(lid)
        phys += ls
    out += [f"Plane Surface(1) = {{{','.join(map(str, loops))}}};", f"Physical Line(1) = {{{','.join(map(str, phys))}}};",
            "Physical Surface(2) = {1};", f"Mesh.MeshSizeMax = {h};", "Mesh.MeshSizeFromPoints = 1;", "Mesh.Algorithm = 6;", "Mesh.MshFileVersion = 2.2;"]
    with open(geo, "w") as f:
        f.write("\n".join(out))
    subprocess.run(["gmsh", "-2", "-format", "msh2", "-o", msh, geo], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lines = open(msh).read().splitlines()
    i = lines.index("$Nodes")
    n = int(lines[i + 1])
    nodes, idx = [], {}
    for k, l in enumerate(lines[i + 2:i + 2 + n]):
        a = l.split()
        idx[int(a[0])] = k
        nodes.append((float(a[1]), float(a[2])))
    i = lines.index("$Elements")
    n = int(lines[i + 1])
    tris, bnd = [], set()
    for l in lines[i + 2:i + 2 + n]:
        a = l.split()
        t, ntag = int(a[1]), int(a[2])
        v = [idx[int(x)] for x in a[3 + ntag:]]
        if t == 2:
            tris.append(tuple(v))
        elif t == 1:
            bnd.update(v)
    return nodes, tris, sorted(bnd), h


def generate(levels_sbm, levels_fit):
    for l in levels_sbm:
        nodes, tris, h = cc.background_mesh(l)
        cc._write_mdpa(os.path.join(HERE, "meshes", f"sbm_{l}.mdpa"), [to_3d(*p) for p in nodes], tris,
                       "ShellThickCorotationalShiftedBoundaryElement3D3N")
        phis = np.array([phi(*p)[0] for p in nodes])
        act = np.all(phis[np.array(tris)] > 0, axis=1)
        print(f"sbm level {l}: h={h:.5f}, {len(tris)} triangles, active {act.sum()}", flush=True)
    for l in levels_fit:
        nodes, tris, bnd, h = fitted_mesh(l)
        cc._write_mdpa(os.path.join(HERE, "meshes", f"fitted_{l}.mdpa"), [to_3d(*p) for p in nodes], tris,
                       "ShellThickElementCorotational3D3N", boundary_nodes=[b + 1 for b in bnd])
        print(f"fitted level {l}: h={h:.5f}, {len(tris)} triangles, {len(bnd)} boundary nodes", flush=True)


if __name__ == "__main__":
    generate(range(1, 6), range(1, 7))
