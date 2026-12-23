"""
Hyperboloid of revolution (Hiller & Bathe [33], DKMQ24 paper Sec 6.7, Tables
19/20). Surface: 1+y^2 = x^2+z^2, -1<=y<=1 (meters). Self-equilibrated normal
pressure p0*cos(2*phi), circumferential period pi (4-fold symmetric),
E=2e11 Pa, nu=0.3, p0=1.0e6 Pa, t=1/1000. Free or clamped at the |y|=1
circular edge.

Three symmetry planes reduce the geometry to 1/8: y=0 (normal Y), phi=0
(normal Z), phi=pi/2 (normal X). The 4th edge, y=1, is either free
(bending-dominated, Table 19) or clamped (membrane-dominated, boundary
layer, Table 20).

Parametrization: for phi in [0,pi/2], y in [0,1]:
  r(y) = sqrt(1+y^2)
  X = r*cos(phi), Y = y, Z = r*sin(phi)
Analytic unit outward normal (derived via tangent cross product):
  n = (cos(phi), -r'(y), sin(phi)) / sqrt(1+r'(y)^2),  r'(y) = y/r(y)
"""
import math


def r_of_y(y):
    return math.sqrt(1.0 + y * y)


def rprime_of_y(y):
    return y / r_of_y(y)


def normal_at(y, phi):
    rp = rprime_of_y(y)
    denom = math.sqrt(1.0 + rp * rp)
    return (math.cos(phi) / denom, -rp / denom, math.sin(phi) / denom)


def _write_mesh(filename, nodes, elems, sym_y0_ids, sym_phi0_ids, sym_phi90_ids,
                 edge_ids, element_name="ShellThickElementCorotational3D3N"):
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

        f.write("Begin Conditions SurfaceLoadCondition3D3N\n")
        for eid, (a, b, c) in enumerate(elems, start=1):
            f.write(f"{eid:8d}{1:8d}{a:8d}{b:8d}{c:8d}\n")
        f.write("End Conditions\n\n")

        def write_nodes_submodelpart(name, ids):
            f.write(f"Begin SubModelPart {name}\n")
            f.write("    Begin SubModelPartNodes\n")
            for nid in ids:
                f.write(f"    {nid}\n")
            f.write("    End SubModelPartNodes\n")
            f.write("End SubModelPart\n\n")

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

        f.write("Begin SubModelPart SurfaceLoad3D_Surface\n")
        f.write("    Begin SubModelPartConditions\n")
        for eid in range(1, len(elems) + 1):
            f.write(f"    {eid}\n")
        f.write("    End SubModelPartConditions\n")
        f.write("End SubModelPart\n\n")

        write_nodes_submodelpart("DISPLACEMENT_sym_y0", sym_y0_ids)
        write_nodes_submodelpart("DISPLACEMENT_sym_phi0", sym_phi0_ids)
        write_nodes_submodelpart("DISPLACEMENT_sym_phi90", sym_phi90_ids)
        # Written unconditionally (used only when case=="clamped"; harmless
        # unused submodelpart when case=="free" -- keeps ONE mesh file per N
        # serving both sub-cases, matching the paper's Table 19/20 pairing).
        write_nodes_submodelpart("DISPLACEMENT_edge_clamped", edge_ids)
        write_nodes_submodelpart("GENERIC_ref_node", [edge_ids[0]])


def _grid(n_y, n_phi):
    """i in [0,n_y]: y=0 (i=0) to y=1 (i=n_y). j in [0,n_phi]: phi=0 (j=0) to phi=pi/2 (j=n_phi)."""
    nodes = {}
    node_id = {}
    nid = 1
    for i in range(n_y + 1):
        y = i / n_y
        r = r_of_y(y)
        for j in range(n_phi + 1):
            phi = (j / n_phi) * (math.pi / 2)
            nodes[nid] = (r * math.cos(phi), y, r * math.sin(phi))
            node_id[(i, j)] = nid
            nid += 1
    elems = []
    for i in range(n_y):
        for j in range(n_phi):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))
    return nodes, node_id, elems


def generate_body_fitted(N, filename):
    """Exact mesh out to y=1 for both sub-cases -- clamped fixes the
    DISPLACEMENT_edge_clamped submodelpart in Python (run_fitted), free
    leaves it unconstrained (pure Neumann pressure, natural free edge)."""
    n_y, n_phi = N, N
    nodes, node_id, elems = _grid(n_y, n_phi)
    sym_y0_ids = [node_id[(0, j)] for j in range(n_phi + 1)]
    sym_phi0_ids = [node_id[(i, 0)] for i in range(n_y + 1)]
    sym_phi90_ids = [node_id[(i, n_phi)] for i in range(n_y + 1)]
    edge_ids = [node_id[(n_y, j)] for j in range(n_phi + 1)]
    _write_mesh(filename, nodes, elems, sym_y0_ids, sym_phi0_ids, sym_phi90_ids, edge_ids)
    return node_id, nodes


def generate_nitsche(N, filename):
    """Conforming Nitsche: same body-fitted mesh, y=1 edge enforced weakly via
    the dedicated Nitsche boundary element -- clamped (target=0) or free (no
    constraint, SBM_CONSTRAINED_DOFS=0) chosen at run time."""
    n_y, n_phi = N, N
    nodes, node_id, elems = _grid(n_y, n_phi)
    sym_y0_ids = [node_id[(0, j)] for j in range(n_phi + 1)]
    sym_phi0_ids = [node_id[(i, 0)] for i in range(n_y + 1)]
    sym_phi90_ids = [node_id[(i, n_phi)] for i in range(n_y + 1)]
    edge_ids = [node_id[(n_y, j)] for j in range(n_phi + 1)]
    _write_mesh(filename, nodes, elems, sym_y0_ids, sym_phi0_ids, sym_phi90_ids, edge_ids,
                element_name="ShellThickCorotationalNitscheBoundaryElement3D3N")
    return node_id, nodes


def generate_sbm(N, filename, alpha=0.5):
    """Immerse the y=1 edge: the y=0 symmetry plane is exact (body-fitted);
    one extra ghost row is added past y=1, uniform spacing chosen so the true
    y=1 boundary sits at fraction alpha between the ghost row and the last
    real row -- the flat-plane analogue of the hypar benchmark's clamped-edge
    immersion. Same mesh serves both clamped and free sub-cases (only
    SBM_CONSTRAINED_DOFS differs at run time)."""
    n_phi = N
    new_dy = 1.0 / (N + alpha)
    nodes = {}
    node_id = {}
    nid = 1
    for i in range(N + 2):  # one extra ghost row beyond the N+1 body-fitted rows
        y = i * new_dy
        r = r_of_y(y)
        for j in range(n_phi + 1):
            phi = (j / n_phi) * (math.pi / 2)
            nodes[nid] = (r * math.cos(phi), y, r * math.sin(phi))
            node_id[(i, j)] = nid
            nid += 1
    elems = []
    for i in range(N + 1):
        for j in range(n_phi):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c))
            elems.append((a, c, d))
    sym_y0_ids = [node_id[(0, j)] for j in range(n_phi + 1)]
    sym_phi0_ids = [node_id[(i, 0)] for i in range(N + 2)]
    sym_phi90_ids = [node_id[(i, n_phi)] for i in range(N + 2)]
    edge_ids = [node_id[(0, j)] for j in range(n_phi + 1)]  # unused (no strong BC on an SBM mesh)
    _write_mesh(filename, nodes, elems, sym_y0_ids, sym_phi0_ids, sym_phi90_ids, edge_ids,
                element_name="ShellThickCorotationalShiftedBoundaryElement3D3N")
    return node_id, nodes


if __name__ == "__main__":
    for N in [4, 8, 16, 32]:
        node_id, nodes = generate_body_fitted(N, f"hyperboloid_fitted_{N}.mdpa")
        print(f"N={N}: fitted nodes={len(nodes)}")
