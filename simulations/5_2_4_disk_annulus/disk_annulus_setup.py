"""
Nonhomogeneous boundary data on an immersed plate (Scovazzi review 2026-12-02).
Exact Reissner--Mindlin solution of Kiendl et al. (2017, CMAME 325), Ex. 5.1 (Chinosi & Lovadina), with load p = f t^3
(eq. (81) of that paper omits the factor t^3), on the disk of radius
R = 0.35 centred at (0.5, 0.5), immersed in a structured background mesh. On the rim, x < 0.5 carries the exact
(non-zero) w and rotations (Dirichlet), x >= 0.5 the exact (non-zero) shear force and edge moment (Neumann).
Sign convention: Kiendl's phi_x = theta_y, phi_y = -theta_x (gamma_x = w,x + theta_y, gamma_y = w,y - theta_x).
"""
import math
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E, NU, KAPPA = 10.92e6, 0.3, 5.0 / 6.0
XC, YC, R = 0.5, 0.5, 0.35
BOX = (0.08, 0.92)
LEVELS = range(6)


def fields(x, y, t):
    """w, phi_x, phi_y, moments (mxx, myy, mxy), shears (qx, qy), load p = f t^3. NH_SCALE (diagnostic) scales all."""
    sc = float(os.environ.get("NH_SCALE", "1"))
    if sc != 1.0:
        w, px, py, m, q, p = _fields(x, y, t)
        return sc * w, sc * px, sc * py, tuple(sc * v for v in m), tuple(sc * v for v in q), sc * p
    return _fields(x, y, t)


def _fields(x, y, t):
    if os.environ.get("NH_FIELD") == "patch":                       # pure-bending patch test (2026-12-02 audit)
        return patch_fields(x, y, t)
    if os.environ.get("NH_FIELD") == "shear":                       # constant-shear field, no load (audit)
        return shear_fields(x, y, t)
    X, Y = x * (x - 1), y * (y - 1)
    w = (x**3 * (x - 1)**3 * y**3 * (y - 1)**3 / 3.0
         - 2 * t**2 / (5 * (1 - NU)) * (y**3 * (y - 1)**3 * X * (5 * x**2 - 5 * x + 1)
                                        + x**3 * (x - 1)**3 * Y * (5 * y**2 - 5 * y + 1)))
    px = -y**3 * (y - 1)**3 * x**2 * (x - 1)**2 * (2 * x - 1)
    py = -x**3 * (x - 1)**3 * y**2 * (y - 1)**2 * (2 * y - 1)
    c = E * t**3 / (6 * (1 - NU**2))
    a = y**3 * (y - 1)**3 * (x - x**2) * (5 * x**2 - 5 * x + 1)
    b = x**3 * (x - 1)**3 * (y - y**2) * (5 * y**2 - 5 * y + 1)
    mxx = c * (a + NU * b)          # sign of Kiendl's (85)-(86) flipped: m = K_b (kappa_xx + nu kappa_yy) with (83)-(84)
    myy = c * (NU * a + b)
    mxy = -E * t**3 / (12 * (1 + NU)) * 3 * y**2 * (y - 1)**2 * (2 * y - 1) * x**2 * (x - 1)**2 * (2 * x - 1)
    qx = -c * (y**3 * (y - 1)**3 * (20 * x**3 - 30 * x**2 + 12 * x - 1)
               + 3 * y * (y - 1) * (5 * y**2 - 5 * y + 1) * x**2 * (x - 1)**2 * (2 * x - 1))
    qy = -c * (x**3 * (x - 1)**3 * (20 * y**3 - 30 * y**2 + 12 * y - 1)
               + 3 * x * (x - 1) * (5 * x**2 - 5 * x + 1) * y**2 * (y - 1)**2 * (2 * y - 1))
    f = E / (12 * (1 - NU**2)) * (12 * Y * (5 * x**2 - 5 * x + 1) * (2 * y**2 * (y - 1)**2 + X * (5 * y**2 - 5 * y + 1))
                                  + 12 * X * (5 * y**2 - 5 * y + 1) * (2 * x**2 * (x - 1)**2 + Y * (5 * x**2 - 5 * x + 1)))
    return w, px, py, (mxx, myy, mxy), (qx, qy), f * t**3


def patch_fields(x, y, t):
    """Constant curvature, zero shear, zero load: w = A/2 xb^2 + B/2 yb^2 + C xb yb, phi = -grad w (gamma = grad w + phi = 0),
    m = D (phi_x,x + nu phi_y,y, nu phi_x,x + phi_y,y, (1 - nu)/2 (phi_x,y + phi_y,x)), same convention as fields()."""
    A, B, C = 1.0e-3, 0.5e-3, 0.3e-3
    xb, yb = x - XC, y - YC
    w = 0.5 * A * xb ** 2 + 0.5 * B * yb ** 2 + C * xb * yb
    px, py = -(A * xb + C * yb), -(B * yb + C * xb)
    Dm = E * t ** 3 / (12 * (1 - NU ** 2))
    return w, px, py, (Dm * (-A - NU * B), Dm * (-NU * A - B), Dm * (1 - NU) / 2 * (-2 * C)), (0.0, 0.0), 0.0


def shear_fields(x, y, t):
    """Cylindrical bending with constant shear, no load: phi_x = -(a xb + b xb^2/2), phi_y = 0, m_xx = -D (a + b xb),
    m_yy = nu m_xx, q_x = dm_xx/dx = -D b, q_y = 0, div q = 0; w from grad w = q / kGt - phi."""
    a, b = 1.0e-3, 1.0e-2
    xb = x - XC
    Dm = E * t ** 3 / (12 * (1 - NU ** 2))
    kGt = 5.0 / 6.0 * E / (2 * (1 + NU)) * t
    w = -Dm * b * xb / kGt + 0.5 * a * xb ** 2 + b * xb ** 3 / 6.0
    mxx = -Dm * (a + b * xb)
    return w, -(a * xb + 0.5 * b * xb ** 2), 0.0, (mxx, NU * mxx, 0.0), (-Dm * b, 0.0), 0.0


GEOM = os.environ.get("NH_GEOM", "disk")   # "annulus" (2026-12-07): outer circle Dirichlet, inner circle (RI) free
RI = 0.15


def closest_on_rim(x, y):
    """Closest point on the true boundary and the outward unit normal of the domain there."""
    dx, dy = x - XC, y - YC
    r = math.hypot(dx, dy)
    if GEOM == "annulus" and r < 0.5 * (R + RI):
        return XC + RI * dx / r, YC + RI * dy / r, (-dx / r, -dy / r)
    return XC + R * dx / r, YC + R * dy / r, (dx / r, dy / r)


def level_set(x, y):
    """Signed distance, positive inside the domain."""
    r = math.hypot(x - XC, y - YC)
    return min(R - r, r - RI) if GEOM == "annulus" else R - r


def near_rim(x, y, tol=0.3 * R):
    r = math.hypot(x - XC, y - YC)
    return abs(r - R) <= tol or (GEOM == "annulus" and abs(r - RI) <= tol)


def dirichlet_values(x, y, t):
    """(u, theta) at the rim point: u = (0, 0, w), theta = (-phi_y, phi_x, 0)."""
    w, px, py, _, _, _ = fields(x, y, t)
    return [0.0, 0.0, w], [-py, px, 0.0]


def neumann_values(x, y, n, t):
    """Line load (0, 0, q.n) and line moment work-conjugate to theta: (-(Mn)_y, (Mn)_x, 0)."""
    _, _, _, (mxx, myy, mxy), (qx, qy), _ = fields(x, y, t)
    mnx, mny = mxx * n[0] + mxy * n[1], mxy * n[0] + myy * n[1]
    return [0.0, 0.0, qx * n[0] + qy * n[1]], [-mny, mnx, 0.0]


def is_dirichlet(x, y):
    if GEOM == "annulus":
        return math.hypot(x - XC, y - YC) > 0.5 * (R + RI)
    return x < XC


# ------------------------------------------------------------------ meshes
def background_mesh(level):
    m = 8 * 2 ** level
    xs = np.linspace(BOX[0], BOX[1], m + 1)
    nodes = [(x, y) for y in xs for x in xs]
    nid = lambda i, j: j * (m + 1) + i
    tris = []
    for j in range(m):
        for i in range(m):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            tris += [(b, c, a), (d, a, c)]      # point-symmetric node order (DSG3 depends on it; 2026-12-03)
    return nodes, tris, (BOX[1] - BOX[0]) / m


def write_mdpa(path, nodes, tris):
    """Elements split into Dirichlet (properties 1, centroid x < 0.5) and Neumann (properties 2) halves."""
    left = [e for e, tr in enumerate(tris) if sum(nodes[k][0] for k in tr) / 3.0 < XC]
    right = [e for e, tr in enumerate(tris) if sum(nodes[k][0] for k in tr) / 3.0 >= XC]
    L = ["Begin ModelPartData", "End ModelPartData", "", "Begin Properties 0", "End Properties", "",
         "Begin Properties 1", "End Properties", "", "Begin Properties 2", "End Properties", "", "Begin Nodes"]
    L += [f"{i + 1:8d} {p[0]:.14f} {p[1]:.14f} 0.0" for i, p in enumerate(nodes)]
    L += ["End Nodes", ""]
    for pid, ids in ((1, left), (2, right)):
        L += [f"Begin Elements ShellThickCorotationalShiftedBoundaryElement3D3N"]
        L += [f"{e + 1:8d} {pid} {tris[e][0] + 1} {tris[e][1] + 1} {tris[e][2] + 1}" for e in ids]
        L += ["End Elements", ""]
    for name, ids in (("Parts_Dirichlet", left), ("Parts_Neumann", right)):
        L += [f"Begin SubModelPart {name}", "    Begin SubModelPartNodes"]
        L += [f"{k + 1:8d}" for k in sorted({k for e in ids for k in tris[e]})]
        L += ["    End SubModelPartNodes", "    Begin SubModelPartElements"]
        L += [f"{e + 1:8d}" for e in ids]
        L += ["    End SubModelPartElements", "End SubModelPart", ""]
    open(path, "w").write("\n".join(L))


def generate_all():
    for lvl in LEVELS:
        nodes, tris, h = background_mesh(lvl)
        write_mdpa(os.path.join(HERE, f"nh_sbm_{lvl}.mdpa"), nodes, tris)
        print(f"level {lvl}: {len(tris)} triangles, h = {h:.5f}")


def l2_error_w(model_part, t):
    import KratosMultiphysics as KM
    gp = [(0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)]
    tot = ref = 0.0
    for e in model_part.Elements:
        if not e.Is(KM.ACTIVE):
            continue
        g = e.GetGeometry()
        xs = [np.array([n.X0, n.Y0]) for n in g]
        us = [n.GetSolutionStepValue(KM.DISPLACEMENT_Z) for n in g]
        area = 0.5 * abs((xs[1][0] - xs[0][0]) * (xs[2][1] - xs[0][1]) - (xs[2][0] - xs[0][0]) * (xs[1][1] - xs[0][1]))
        for (a, b, c) in gp:
            p = a * xs[0] + b * xs[1] + c * xs[2]
            we = fields(p[0], p[1], t)[0]
            tot += area / 3.0 * (a * us[0] + b * us[1] + c * us[2] - we) ** 2
            ref += area / 3.0 * we ** 2
    return math.sqrt(tot), math.sqrt(tot / ref)


if __name__ == "__main__":
    generate_all()
