"""
Hook problem (MITC3+/MITC4+ paper, Sec. 3.6 / Fig. 15), from ref [30]. Two circular
arcs (curvature reversal, a real "hook" shape) lying in the XY plane, extruded straight
in Z (width direction b=20). R1=14, theta1=60deg, R2=46, theta2=150deg, thickness t=2.0,
E=3.3e3, nu=0.3, P=1.0 uniformly distributed traction at the free tip A, clamped at the
far end. Reference w_ref=4.82482 (MITC9, N=64).

Geometry reconstruction (not given as explicit coordinates in the source, only as two
radii+angles): arc 2 (R2) center O2 at the origin; point A sits at angle 180 deg from O2
(i.e. A=(-R2,0)); the arc sweeps clockwise (decreasing angle) through theta2 to a
junction at angle (180-theta2) deg. Arc 1 (R1) continues from the junction with a
tangent-continuous, curvature-REVERSED turn (the actual "hook" -- an S-shaped junction,
not a smooth continuation of the same curvature sign) through theta1 to the clamped end.
Orientation (which axis is "up", sign of Z) was resolved empirically against w_ref, the
same way the twisted-beam load-direction convention was -- see session notes.
"""
import math

R1 = 14.0
THETA1 = math.radians(60.0)
R2 = 46.0
THETA2 = math.radians(150.0)
B = 20.0


def _centerline(n_len_per_arc):
    """Returns list of (x,y) for i=0..2*n_len_per_arc (arc2 then arc1, sharing the
    junction node)."""
    pts = []
    O2 = (0.0, 0.0)
    phi0 = math.pi  # A at 180 deg from O2
    for i in range(n_len_per_arc + 1):
        s = i / n_len_per_arc
        phi = phi0 - s * THETA2
        pts.append((O2[0] + R2 * math.cos(phi), O2[1] + R2 * math.sin(phi)))

    junction = pts[-1]
    x_dir = (math.cos(phi0 - THETA2), math.sin(phi0 - THETA2))  # radial dir at junction
    O1 = (junction[0] + R1 * x_dir[0], junction[1] + R1 * x_dir[1])
    phi1_0 = (phi0 - THETA2) + math.pi  # junction relative to O1 (opposite radial dir)
    for i in range(1, n_len_per_arc + 1):
        s = i / n_len_per_arc
        phi = phi1_0 + s * THETA1
        pts.append((O1[0] + R1 * math.cos(phi), O1[1] + R1 * math.sin(phi)))
    return pts


def _write_mesh(filename, nodes, elems, clamped_ids, tip_load_ids, tip_load_weights, ref_node_id,
                 element_name="ShellThickElementCorotational3D3N"):
    with open(filename, 'w') as f:
        f.write("Begin ModelPartData\nEnd ModelPartData\n\n")
        f.write("Begin Properties 0\nEnd Properties\n\n")
        f.write("Begin Properties 1\nEnd Properties\n\n")
        f.write("Begin Nodes\n")
        for nid in sorted(nodes):
            x, y, z = nodes[nid]
            f.write(f"{nid:8d}{x:16.10f}{y:16.10f}{z:16.10f}\n")
        f.write("End Nodes\n\n")
        f.write(f"Begin Elements {element_name}\n")
        for eid, (a, b, c) in enumerate(elems, start=1):
            f.write(f"{eid:8d}{1:8d}{a:8d}{b:8d}{c:8d}\n")
        f.write("End Elements\n\n")

        cond_start = len(elems) + 1
        f.write("Begin Conditions PointLoadCondition3D1N\n")
        for k, nid in enumerate(tip_load_ids):
            f.write(f"{cond_start + k:8d}{1:8d}{nid:8d}\n")
        f.write("End Conditions\n\n")

        f.write("Begin SubModelPart Parts_Solid_Structure\n")
        f.write("    Begin SubModelPartNodes\n")
        for nid in sorted(nodes):
            f.write(f"    {nid}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("    Begin SubModelPartElements\n")
        for eid in range(1, len(elems) + 1):
            f.write(f"    {eid}\n")
        f.write("    End SubModelPartElements\n")
        f.write("End SubModelPart\n\n")

        f.write("Begin SubModelPart DISPLACEMENT_clamped\n")
        f.write("    Begin SubModelPartNodes\n")
        for nid in clamped_ids:
            f.write(f"    {nid}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("End SubModelPart\n\n")

        f.write("Begin SubModelPart PointLoad3D_Neumann\n")
        f.write("    Begin SubModelPartNodes\n")
        for nid in tip_load_ids:
            f.write(f"    {nid}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("    Begin SubModelPartConditions\n")
        for k in range(len(tip_load_ids)):
            f.write(f"    {cond_start + k}\n")
        f.write("    End SubModelPartConditions\n")
        f.write("End SubModelPart\n\n")

        f.write("Begin SubModelPart GENERIC_ref_node\n")
        f.write("    Begin SubModelPartNodes\n")
        f.write(f"    {ref_node_id}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("End SubModelPart\n")

    return tip_load_weights


def generate_body_fitted(N, filename):
    n_len_per_arc = 3 * N
    n_w = N
    centerline = _centerline(n_len_per_arc)  # 6N+1 points
    n_len = 2 * n_len_per_arc

    nodes = {}
    node_id = {}
    nid = 1
    for i in range(n_len + 1):
        cx, cy = centerline[i]
        for j in range(n_w + 1):
            z = -B / 2 + B * j / n_w
            nodes[nid] = (cx, cy, z)
            node_id[(i, j)] = nid
            nid += 1

    elems = []
    for i in range(n_len):
        for j in range(n_w):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))

    clamped_ids = [node_id[(n_len, j)] for j in range(n_w + 1)]
    tip_load_ids = [node_id[(0, j)] for j in range(n_w + 1)]
    dz = B / n_w
    tip_load_weights = [dz / 2 if (j == 0 or j == n_w) else dz for j in range(n_w + 1)]
    ref_node_id = node_id[(0, n_w // 2)]

    _write_mesh(filename, nodes, elems, clamped_ids, tip_load_ids, tip_load_weights, ref_node_id)
    return ref_node_id, tip_load_weights, tip_load_ids


def _centerline_sbm(n_len_per_arc, alpha=0.5):
    """Same as _centerline but arc 1 (the clamped end) gets one extra ghost point past
    theta1, with spacing adjusted so the true clamped boundary sits at fraction alpha
    between the last real point and the ghost point. Arc 2 (point A, not immersed) is
    unchanged/anchored."""
    pts = []
    O2 = (0.0, 0.0)
    phi0 = math.pi
    for i in range(n_len_per_arc + 1):
        s = i / n_len_per_arc
        phi = phi0 - s * THETA2
        pts.append((O2[0] + R2 * math.cos(phi), O2[1] + R2 * math.sin(phi)))

    junction = pts[-1]
    x_dir = (math.cos(phi0 - THETA2), math.sin(phi0 - THETA2))
    O1 = (junction[0] + R1 * x_dir[0], junction[1] + R1 * x_dir[1])
    phi1_0 = (phi0 - THETA2) + math.pi
    new_dtheta1 = THETA1 / (n_len_per_arc + alpha)
    for i in range(1, n_len_per_arc + 2):  # one extra ghost point
        phi = phi1_0 + i * new_dtheta1
        pts.append((O1[0] + R1 * math.cos(phi), O1[1] + R1 * math.sin(phi)))
    return pts


def generate_nitsche(N, filename):
    n_len_per_arc = 3 * N
    n_w = N
    centerline = _centerline(n_len_per_arc)
    n_len = 2 * n_len_per_arc

    nodes = {}
    node_id = {}
    nid = 1
    for i in range(n_len + 1):
        cx, cy = centerline[i]
        for j in range(n_w + 1):
            z = -B / 2 + B * j / n_w
            nodes[nid] = (cx, cy, z)
            node_id[(i, j)] = nid
            nid += 1

    elems = []
    for i in range(n_len):
        for j in range(n_w):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))

    clamped_ids = [node_id[(n_len, j)] for j in range(n_w + 1)]
    tip_load_ids = [node_id[(0, j)] for j in range(n_w + 1)]
    ref_node_id = node_id[(0, n_w // 2)]

    _write_mesh(filename, nodes, elems, clamped_ids, tip_load_ids, None, ref_node_id,
                element_name="ShellThickCorotationalNitscheBoundaryElement3D3N")
    return ref_node_id


def generate_sbm(N, alpha=0.5, filename="hook_sbm_0.mdpa"):
    n_len_per_arc = 3 * N
    n_w = N
    centerline = _centerline_sbm(n_len_per_arc, alpha)  # 2*n_len_per_arc+2 points
    n_len = 2 * n_len_per_arc + 1  # one extra ghost row past the clamped end

    nodes = {}
    node_id = {}
    nid = 1
    for i in range(n_len + 1):
        cx, cy = centerline[i]
        for j in range(n_w + 1):
            z = -B / 2 + B * j / n_w
            nodes[nid] = (cx, cy, z)
            node_id[(i, j)] = nid
            nid += 1

    elems = []
    for i in range(n_len):
        for j in range(n_w):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))

    tip_load_ids = [node_id[(0, j)] for j in range(n_w + 1)]
    ref_node_id = node_id[(0, n_w // 2)]

    _write_mesh(filename, nodes, elems, [], tip_load_ids, None, ref_node_id,
                element_name="ShellThickCorotationalShiftedBoundaryElement3D3N")
    return ref_node_id


if __name__ == "__main__":
    for N in [2, 4, 8, 16, 32]:
        fname = f"hook_fitted_{N}.mdpa"
        ref_id, weights, load_ids = generate_body_fitted(N, fname)
        print(f"N={N}: wrote {fname}, ref_node_id={ref_id}, n_load_nodes={len(load_ids)}")

        fname_n = f"hook_nitsche_{N}.mdpa"
        ref_id_n = generate_nitsche(N, fname_n)
        print(f"N={N}: wrote {fname_n}, ref_node_id={ref_id_n}")

        fname_s = f"hook_sbm_{N}.mdpa"
        ref_id_s = generate_sbm(N, filename=fname_s)
        print(f"N={N}: wrote {fname_s}, ref_node_id={ref_id_s}")
