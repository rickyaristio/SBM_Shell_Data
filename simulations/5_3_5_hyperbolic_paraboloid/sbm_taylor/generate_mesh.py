"""
Hyperbolic Paraboloid, doubly-curved (saddle) shell benchmark. Half-model:
X in [0,0.5], Y in [-0.5,0.5], surface Z = Y^2 - X^2 (negative Gaussian
curvature). Corners (paper's own labels): D=(0,0.5) A=(0.5,0.5) B=(0.5,-0.5)
C=(0,-0.5).

  AD (Y=0.5, X in [0,0.5]): fully clamped (u=0, theta=0) -- SBM immerses this edge.
  CD (X=0):                 symmetry -- u_x=0, rot_y=0, rot_z=0. Always body-fitted.
  AB (X=0.5), BC (Y=-0.5):  free, no constraint.

E=2e11 Pa, nu=0.3, t=0.001 m (L/t=1000), DENSITY=360 (self-weight only, via
VOLUME_ACCELERATION modulus=1, direction -Z -- NOT physical gravity, a
distributed load density matching the source benchmark's own convention).

Tracked quantity: W_C = DISPLACEMENT_Z at C=(X=0,Y=-0.5) -- always exact
body-fitted position on every mesh variant, since it sits on the anchor
(unshifted) end of the SBM-shifted Y axis. Reference W_C = 28.780e-5 m.

Mesh: N divisions in X, 2N divisions in Y (paper's own N x 2N convention).
DISTANCE = 0.5 - Y (exact signed distance to the Y=0.5 clamped plane; positive
inside the real domain, negative past it -- same convention as every other
benchmark's immersed edge in this suite).
"""


def _grid(n_x, y_vals):
    x_vals = [0.5 * i / n_x for i in range(n_x + 1)]
    nodes = {}
    node_id = {}
    nid = 1
    for j, y in enumerate(y_vals):
        for i, x in enumerate(x_vals):
            z = y * y - x * x
            nodes[nid] = (x, y, z)
            node_id[(i, j)] = nid
            nid += 1
    elems = []
    for j in range(len(y_vals) - 1):
        for i in range(n_x):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))
    return nodes, node_id, elems


def _write_mesh(filename, nodes, elems, sym_ids, clamped_ids, ref_node,
                 element_name, write_clamped):
    with open(filename, 'w') as f:
        f.write("Begin ModelPartData\nEnd ModelPartData\n\n")
        f.write("Begin Properties 0\nEnd Properties\n\nBegin Properties 1\nEnd Properties\n\n")
        f.write("Begin Nodes\n")
        for nid in sorted(nodes):
            x, y, z = nodes[nid]
            f.write(f"{nid:8d}{x:16.10f}{y:16.10f}{z:16.10f}\n")
        f.write("End Nodes\n\n")

        f.write(f"Begin Elements {element_name}\n")
        for eid, (a, b, c) in enumerate(elems, start=1):
            f.write(f"{eid:8d}{1:8d}{a:8d}{b:8d}{c:8d}\n")
        f.write("End Elements\n\n")

        f.write("Begin SubModelPart Parts_Solid_Structure\n    Begin SubModelPartNodes\n")
        for nid in sorted(nodes):
            f.write(f"    {nid}\n")
        f.write("    End SubModelPartNodes\n    Begin SubModelPartElements\n")
        for eid in range(1, len(elems) + 1):
            f.write(f"    {eid}\n")
        f.write("    End SubModelPartElements\nEnd SubModelPart\n\n")

        f.write("Begin SubModelPart DISPLACEMENT_sym\n    Begin SubModelPartNodes\n")
        for nid in sym_ids:
            f.write(f"    {nid}\n")
        f.write("    End SubModelPartNodes\nEnd SubModelPart\n\n")

        if write_clamped:
            f.write("Begin SubModelPart DISPLACEMENT_clamped\n    Begin SubModelPartNodes\n")
            for nid in clamped_ids:
                f.write(f"    {nid}\n")
            f.write("    End SubModelPartNodes\nEnd SubModelPart\n\n")

        f.write("Begin SubModelPart GENERIC_ref_node\n    Begin SubModelPartNodes\n")
        f.write(f"    {ref_node}\n    End SubModelPartNodes\nEnd SubModelPart\n")


def generate_body_fitted(N, filename):
    """Exact mesh out to Y=0.5: clamped edge (AD) fixed via a strong BC on the
    DISPLACEMENT_clamped submodelpart (baked directly into ProjectParameters.json)."""
    n_x, n_y = N, 2 * N
    he_y = 1.0 / n_y
    y_vals = [-0.5 + j * he_y for j in range(n_y + 1)]
    nodes, node_id, elems = _grid(n_x, y_vals)
    sym_ids = [node_id[(0, j)] for j in range(len(y_vals))]
    clamped_ids = [node_id[(i, n_y)] for i in range(n_x + 1)]
    ref_node = node_id[(0, 0)]
    _write_mesh(filename, nodes, elems, sym_ids, clamped_ids, ref_node,
                "ShellThickElementCorotational3D3N", write_clamped=True)
    return node_id, nodes


def generate_nitsche(N, filename):
    """Conforming Nitsche: same body-fitted mesh, Y=0.5 edge enforced weakly via
    the dedicated Nitsche boundary element (target displacement/rotation = 0,
    set at run time)."""
    n_x, n_y = N, 2 * N
    he_y = 1.0 / n_y
    y_vals = [-0.5 + j * he_y for j in range(n_y + 1)]
    nodes, node_id, elems = _grid(n_x, y_vals)
    sym_ids = [node_id[(0, j)] for j in range(len(y_vals))]
    clamped_ids = [node_id[(i, n_y)] for i in range(n_x + 1)]
    ref_node = node_id[(0, 0)]
    _write_mesh(filename, nodes, elems, sym_ids, clamped_ids, ref_node,
                "ShellThickCorotationalNitscheBoundaryElement3D3N", write_clamped=False)
    return node_id, nodes


def generate_sbm(N, filename, alpha=0.5):
    """Immerse the Y=0.5 edge: the X=0 symmetry plane is exact (body-fitted); one
    extra ghost row is added past the true Y=0.5 boundary, with uniform spacing
    chosen so the true boundary sits at fraction alpha between the last real row
    and the ghost row -- same convention as every other SBM benchmark here."""
    n_x, n_y = N, 2 * N
    he_y = 1.0 / (n_y + alpha)
    y_vals = [-0.5 + j * he_y for j in range(n_y + 2)]
    assert y_vals[-2] < 0.5 < y_vals[-1]
    nodes, node_id, elems = _grid(n_x, y_vals)
    sym_ids = [node_id[(0, j)] for j in range(len(y_vals))]
    ref_node = node_id[(0, 0)]
    _write_mesh(filename, nodes, elems, sym_ids, [], ref_node,
                "ShellThickCorotationalShiftedBoundaryElement3D3N", write_clamped=False)
    return node_id, nodes


if __name__ == "__main__":
    for N in [4, 8, 16, 32]:
        node_id, nodes = generate_body_fitted(N, f"hypar_fitted_{N}.mdpa")
        print(f"N={N}: fitted nodes={len(nodes)}")
