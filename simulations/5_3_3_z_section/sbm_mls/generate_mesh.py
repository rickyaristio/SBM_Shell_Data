"""
NAFEMS LE5 Z-section cantilever under torsion (folded shell, sharp 90-degree
creases -- not a curved surface). Lx=10, Ly=2, Lz=1, h=0.1, E=210 GPa,
nu=0.3. Web lies in the X-Y plane at Z=0, spanning Y in [-1,1]. Two flanges
extend in Z at the web's two edges, in OPPOSITE directions (the actual
Z-fold):
  flange 1 at Y=-1, spanning Z in [-1,0]
  flange 2 at Y=+1, spanning Z in [0,1]
Clamped at X=0. Tip (X=10) loaded by two uniformly distributed Z-tractions
across each flange's own width, fz=0.60 MN each, opposite directions (a
torque couple). Target: point A=(2.5,-1,-1) (free edge of flange 1),
sigma_x = -111.215 MPa (NAFEMS LE5 reference).

Cross-section profile (Y,Z), index j, N divisions per unit length
(flange=N each, web=2N, total profile=4N):
  j in [0,N]:   flange1 (Y=-1), Z = -1 + j/N        -- j=0 is point A
  j in [N,3N]:  web (Z=0),      Y = -1 + (j-N)/N
  j in [3N,4N]: flange2 (Y=1),  Z = (j-3N)/N

Two-parameter mesh refinement: N controls cross-section discretization
(flange/web element count), M controls the number of divisions along the
X axis (length). M is capped at 64 through N=32 to keep runtime down, then
doubled to 128 at N=64 to keep the element aspect ratio from blowing out
(cross-section elements shrink by 2x every N-doubling while length elements
stay fixed unless M grows too) -- this matches the mesh levels already
validated in earlier scratch runs of this benchmark.
"""

L = 10.0
FLANGE_H = 1.0  # Lz
WEB_W = 2.0     # Ly
T = 0.1

N_TO_M = {2: 16, 4: 32, 8: 64, 16: 64, 32: 64, 64: 128, 128: 128}


def _profile_point(j, N):
    if j <= N:
        return (-1.0, -1.0 + j / N)
    elif j <= 3 * N:
        return (-1.0 + (j - N) / N, 0.0)
    else:
        return (1.0, (j - 3 * N) / N)


def _write_mesh(filename, nodes, elems, clamped_ids, tip_f1_ids, tip_f2_ids,
                 pointA_id, element_name="ShellThickElementCorotational3D3N"):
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
        all_load_ids = tip_f1_ids + tip_f2_ids
        f.write("Begin Conditions PointLoadCondition3D1N\n")
        for k, nid in enumerate(all_load_ids):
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

        f.write("Begin SubModelPart PointLoadF1_Neumann\n")
        f.write("    Begin SubModelPartNodes\n")
        for nid in tip_f1_ids:
            f.write(f"    {nid}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("    Begin SubModelPartConditions\n")
        for k in range(len(tip_f1_ids)):
            f.write(f"    {cond_start + k}\n")
        f.write("    End SubModelPartConditions\n")
        f.write("End SubModelPart\n\n")

        f.write("Begin SubModelPart PointLoadF2_Neumann\n")
        f.write("    Begin SubModelPartNodes\n")
        for nid in tip_f2_ids:
            f.write(f"    {nid}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("    Begin SubModelPartConditions\n")
        for k in range(len(tip_f2_ids)):
            f.write(f"    {cond_start + len(tip_f1_ids) + k}\n")
        f.write("    End SubModelPartConditions\n")
        f.write("End SubModelPart\n\n")

        f.write("Begin SubModelPart GENERIC_pointA\n")
        f.write("    Begin SubModelPartNodes\n")
        f.write(f"    {pointA_id}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("End SubModelPart\n")


def _grid(N, M):
    n_prof = 4 * N
    nodes = {}
    node_id = {}
    nid = 1
    for i in range(M + 1):
        x = L * i / M
        for j in range(n_prof + 1):
            y, z = _profile_point(j, N)
            nodes[nid] = (x, y, z)
            node_id[(i, j)] = nid
            nid += 1
    elems = []
    for i in range(M):
        for j in range(n_prof):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))
    return nodes, node_id, elems


def generate_body_fitted(N, filename):
    """Exact mesh, clamped at X=0 (DISPLACEMENT_clamped submodelpart fixed in
    Python), free tip at X=10 carries the torque-couple point loads."""
    M = N_TO_M[N]
    assert M % 4 == 0, "M must be a multiple of 4 for X=2.5 to land on a node"
    n_prof = 4 * N
    nodes, node_id, elems = _grid(N, M)

    clamped_ids = [node_id[(0, j)] for j in range(n_prof + 1)]
    tip_f1_ids = [node_id[(M, j)] for j in range(0, N + 1)]
    tip_f2_ids = [node_id[(M, j)] for j in range(3 * N, 4 * N + 1)]
    i_A = (M * 25) // 100  # X=2.5
    pointA_id = node_id[(i_A, 0)]  # flange1 free edge, X=2.5 -- exactly point A

    _write_mesh(filename, nodes, elems, clamped_ids, tip_f1_ids, tip_f2_ids, pointA_id)
    return pointA_id, tip_f1_ids, tip_f2_ids


def generate_nitsche(N, filename):
    """Conforming Nitsche: same body-fitted mesh, X=0 clamped end enforced
    weakly via the dedicated Nitsche boundary element."""
    M = N_TO_M[N]
    n_prof = 4 * N
    nodes, node_id, elems = _grid(N, M)

    clamped_ids = [node_id[(0, j)] for j in range(n_prof + 1)]
    tip_f1_ids = [node_id[(M, j)] for j in range(0, N + 1)]
    tip_f2_ids = [node_id[(M, j)] for j in range(3 * N, 4 * N + 1)]
    i_A = (M * 25) // 100
    pointA_id = node_id[(i_A, 0)]

    _write_mesh(filename, nodes, elems, clamped_ids, tip_f1_ids, tip_f2_ids, pointA_id,
                element_name="ShellThickCorotationalNitscheBoundaryElement3D3N")
    return pointA_id, tip_f1_ids, tip_f2_ids


def generate_sbm(N, filename, alpha=0.5):
    """Immerse the clamped end (X=0): the free tip (X=L) is anchored exactly
    as in the body-fitted mesh; one extra ghost row is added past X=0
    (negative x), with uniform spacing chosen so the true X=0 boundary sits
    at fraction alpha between the ghost row and the first real row."""
    M = N_TO_M[N]
    n_prof = 4 * N
    new_dx = L / (M + alpha)

    nodes = {}
    node_id = {}
    nid = 1
    for i in range(M + 2):  # one extra ghost row beyond the M+1 body-fitted rows
        x = L - i * new_dx
        for j in range(n_prof + 1):
            y, z = _profile_point(j, N)
            nodes[nid] = (x, y, z)
            node_id[(i, j)] = nid
            nid += 1

    elems = []
    for i in range(M + 1):
        for j in range(n_prof):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))

    tip_f1_ids = [node_id[(0, j)] for j in range(0, N + 1)]  # i=0 is the anchored free tip (X=L)
    tip_f2_ids = [node_id[(0, j)] for j in range(3 * N, 4 * N + 1)]

    i_A = M - (M * 25) // 100  # X=2.5 measured from the anchored tip end (i=0 at X=L)
    pointA_id = node_id[(i_A, 0)]

    _write_mesh(filename, nodes, elems, [], tip_f1_ids, tip_f2_ids, pointA_id,
                element_name="ShellThickCorotationalShiftedBoundaryElement3D3N")
    return pointA_id, tip_f1_ids, tip_f2_ids


if __name__ == "__main__":
    for N in [2, 4, 8, 16, 32, 64]:
        fname = f"zsection_fitted_{N}.mdpa"
        pA, f1_ids, f2_ids = generate_body_fitted(N, fname)
        print(f"N={N} M={N_TO_M[N]}: wrote {fname}, pointA={pA}, n_f1_load={len(f1_ids)}, n_f2_load={len(f2_ids)}")
