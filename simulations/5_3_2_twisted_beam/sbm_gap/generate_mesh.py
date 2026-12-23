"""
MacNeal-Harder twisted beam (Fig. 13 of the MITC3+/MITC4+ paper): a rectangular strip
of length L=12, width b=1.1, twisted 90 degrees (linearly in x) from the clamped root
(x=0) to the free tip (x=L). Mesh is N x 6N (N across the width, 6N along the length).

Midsurface parametrization: for x in [0,L], eta in [-b/2,b/2], theta(x) = (x/L)*(pi/2):
  X = x
  Y = eta*cos(theta)
  Z = eta*sin(theta)
Point A (tip center, eta=0, x=L) = (L, 0, 0).
"""
import math

L = 12.0
B = 1.1


def _write_mesh(filename, nodes, elems, clamped_ids, tip_center_id, element_name="ShellThickElementCorotational3D3N"):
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

        cond_id = len(elems) + 1
        f.write("Begin Conditions PointLoadCondition3D1N\n")
        f.write(f"{cond_id:8d}{1:8d}{tip_center_id:8d}\n")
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
        f.write(f"    {tip_center_id}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("    Begin SubModelPartConditions\n")
        f.write(f"    {cond_id}\n")
        f.write("    End SubModelPartConditions\n")
        f.write("End SubModelPart\n\n")

        f.write("Begin SubModelPart GENERIC_ref_node\n")
        f.write("    Begin SubModelPartNodes\n")
        f.write(f"    {tip_center_id}\n")
        f.write("    End SubModelPartNodes\n")
        f.write("End SubModelPart\n")


def generate_body_fitted(N, filename):
    n_len = 6 * N   # divisions along length
    n_w = N         # divisions across width

    nodes = {}
    node_id = {}
    nid = 1
    for i in range(n_len + 1):
        x = L * i / n_len
        theta = (x / L) * (math.pi / 2)
        c, s = math.cos(theta), math.sin(theta)
        for j in range(n_w + 1):
            eta = -B / 2 + B * j / n_w
            X = x
            Y = eta * c
            Z = eta * s
            nodes[nid] = (X, Y, Z)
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

    clamped_ids = [node_id[(0, j)] for j in range(n_w + 1)]
    tip_center_id = node_id[(n_len, n_w // 2)]

    _write_mesh(filename, nodes, elems, clamped_ids, tip_center_id)
    return tip_center_id


def generate_nitsche(N, filename):
    """Same geometry as body-fitted, but with the dedicated Nitsche boundary element
    (clamped edge enforced weakly, via DISTANCE + a tiny numerical epsilon offset at
    runtime -- see claude_twisted_v2_combos.py)."""
    n_len = 6 * N
    n_w = N

    nodes = {}
    node_id = {}
    nid = 1
    for i in range(n_len + 1):
        x = L * i / n_len
        theta = (x / L) * (math.pi / 2)
        c, s = math.cos(theta), math.sin(theta)
        for j in range(n_w + 1):
            eta = -B / 2 + B * j / n_w
            nodes[nid] = (x, eta * c, eta * s)
            node_id[(i, j)] = nid
            nid += 1

    elems = []
    for i in range(n_len):
        for j in range(n_w):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c2 = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c2))
            elems.append((a, c2, d))

    clamped_ids = [node_id[(0, j)] for j in range(n_w + 1)]
    tip_center_id = node_id[(n_len, n_w // 2)]

    _write_mesh(filename, nodes, elems, clamped_ids, tip_center_id,
                element_name="ShellThickCorotationalNitscheBoundaryElement3D3N")
    return tip_center_id


def generate_sbm(N, alpha=0.5, filename="twisted_sbm_0.mdpa"):
    """Immerse the clamped end (x=0): free tip (x=L) is anchored exactly as in the
    body-fitted mesh; one extra ghost row is added past x=0 (negative x), with uniform
    spacing chosen so the true x=0 boundary sits at fraction alpha between the ghost
    row and the first real row (same alpha convention as the other benchmarks)."""
    n_len = 6 * N
    n_w = N
    new_dx = L / (n_len + alpha)

    nodes = {}
    node_id = {}
    nid = 1
    for i in range(n_len + 2):  # one extra ghost row beyond the n_len+1 body-fitted rows
        x = L - i * new_dx
        theta = (x / L) * (math.pi / 2)
        c, s = math.cos(theta), math.sin(theta)
        for j in range(n_w + 1):
            eta = -B / 2 + B * j / n_w
            nodes[nid] = (x, eta * c, eta * s)
            node_id[(i, j)] = nid
            nid += 1

    elems = []
    for i in range(n_len + 1):
        for j in range(n_w):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c2 = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            elems.append((a, b, c2))
            elems.append((a, c2, d))

    tip_center_id = node_id[(0, n_w // 2)]  # i=0 is the anchored free tip (x=L)

    _write_mesh(filename, nodes, elems, [], tip_center_id,
                element_name="ShellThickCorotationalShiftedBoundaryElement3D3N")
    return tip_center_id


if __name__ == "__main__":
    for N in [2, 4, 8, 16, 32]:
        fname = f"twisted_fitted_{N}.mdpa"
        tip_id = generate_body_fitted(N, fname)
        print(f"N={N}: wrote {fname}, tip_center_id={tip_id}")

        fname_n = f"twisted_nitsche_{N}.mdpa"
        tip_id_n = generate_nitsche(N, fname_n)
        print(f"N={N}: wrote {fname_n}, tip_center_id={tip_id_n}")

        fname_s = f"twisted_sbm_{N}.mdpa"
        tip_id_s = generate_sbm(N, filename=fname_s)
        print(f"N={N}: wrote {fname_s}, tip_center_id={tip_id_s}")
