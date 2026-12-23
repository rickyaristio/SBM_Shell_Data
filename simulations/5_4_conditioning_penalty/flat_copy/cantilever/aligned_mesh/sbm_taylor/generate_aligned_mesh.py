"""
Regenerate the cantilever background mesh with a domain extent chosen so
that x=0 (the true boundary) sits at a CONSTANT, NON-DEGENERATE d/h=0.5
(exactly halfway between two grid nodes) at every refinement level, instead
of the original GiD meshes' fixed x in [-0.08, 4.0] (which puts x=0 at an
irregular, non-vanishing, non-monotonic fractional offset from the nearest
grid line -- the "d/h sawtooth" root-caused this session).

Note: placing x=0 EXACTLY on a grid node (d/h=0) was tried first and hits a
degenerate case -- ShiftedBoundaryMeshlessInterfaceUtility::
CalculateExtensionOperator throws "Condition number of the matrix is too
high" (~1e22), i.e. some local stencil matrix goes singular when the true
boundary coincides exactly with a background-mesh line. d/h=0.5 (halfway
between nodes) avoids that degeneracy while still eliminating the sawtooth.

x_min(level) = -0.5 * h(level), x_max = 4.0 always (exact tip position).
h(level) = 4.0 / (N_x(level) - 0.5), N_x(level) = 4*2^level + 1 -- this
does not hit h = 1/2^level exactly, but halves smoothly and monotonically
(ratio climbs 1.89 -> 2.00 across the levels used this session), unlike the
original mesh's non-monotonic sawtooth. y in [0, 1], N_y = 4*2^level,
unchanged from the original meshes.

Replicates the exact node/element/condition numbering convention of the
original GiD-authored cook_membrane_sbm_ref_*.mdpa files (reverse-engineered
by inspection of cook_membrane_sbm_ref_0.mdpa), so it's a drop-in mesh for
the same ProjectParameters.json / test harnesses used all session.
"""
import sys

X_MAX = 4.0
Y_MIN, Y_MAX = 0.0, 1.0


def generate(level, out_path):
    n_x = 4 * (2 ** level) + 1        # -> h = 4.0/(n_x - 0.5), d/h = 0.5 exactly
    h_x = X_MAX / (n_x - 0.5)
    x_min = -0.5 * h_x
    n_y = 4 * (2 ** level)   # elements in y -> unchanged from original meshes
    n_rows = n_y + 1

    def node_id(col, row):
        return col * n_rows + row + 1

    xs = [X_MAX - col * h_x for col in range(n_x + 1)]  # col=0 -> x=X_MAX
    ys = [Y_MAX - (Y_MAX - Y_MIN) * row / n_y for row in range(n_y + 1)]          # row=0 -> y=Y_MAX

    lines = []
    lines.append("Begin ModelPartData")
    lines.append("//  VARIABLE_NAME value")
    lines.append("End ModelPartData")
    lines.append("")
    lines.append("Begin Properties 0")
    lines.append("End Properties")
    lines.append("Begin Nodes")
    for col in range(n_x + 1):
        for row in range(n_rows):
            nid = node_id(col, row)
            lines.append(f"{nid:6d} {xs[col]:.10f} {ys[row]:.10f} 0.0000000000")
    lines.append("End Nodes")
    lines.append("")
    lines.append("")

    elem_lines = []
    eid = 1
    elem_ids_all = []
    for row in range(n_y - 1, -1, -1):
        for col in range(n_x - 1, -1, -1):
            tr = node_id(col, row)
            tl = node_id(col + 1, row)
            br = node_id(col, row + 1)
            bl = node_id(col + 1, row + 1)
            elem_lines.append(f"{eid:8d} 0 {br:6d} {tr:6d} {bl:6d}")
            elem_ids_all.append(eid)
            eid += 1
            elem_lines.append(f"{eid:8d} 0 {tr:6d} {tl:6d} {bl:6d}")
            elem_ids_all.append(eid)
            eid += 1

    lines.append("Begin Elements ShellThickCorotationalShiftedBoundaryElement3D3N// GUI group identifier: Structure")
    lines.extend(elem_lines)
    lines.append("End Elements")
    lines.append("")

    # Tip line load condition on the col=0 (x=X_MAX) column, same convention
    # as the original: condition ids start at 2, connecting (row+1,row) pairs
    # from bottom to top.
    cond_lines = []
    cond_ids = []
    cid = 2
    for row in range(n_y - 1, -1, -1):
        n_hi = node_id(0, row + 1)
        n_lo = node_id(0, row)
        cond_lines.append(f"{cid:6d} 0 {n_hi:6d} {n_lo:6d}")
        cond_ids.append(cid)
        cid += 1

    lines.append("Begin Conditions LineLoadCondition3D2N// GUI group identifier: RightEdge")
    lines.extend(cond_lines)
    lines.append("End Conditions")
    lines.append("")

    all_node_ids = [node_id(col, row) for col in range(n_x + 1) for row in range(n_rows)]
    tip_node_ids = [node_id(0, row) for row in range(n_rows)]

    lines.append("Begin SubModelPart Parts_Solid_Structure // Group Structure // Subtree Parts_Solid")
    lines.append("    Begin SubModelPartNodes")
    for nid in all_node_ids:
        lines.append(f"{nid:8d}")
    lines.append("    End SubModelPartNodes")
    lines.append("    Begin SubModelPartElements")
    for eid_ in elem_ids_all:
        lines.append(f"{eid_:8d}")
    lines.append("    End SubModelPartElements")
    lines.append("End SubModelPart")

    lines.append("Begin SubModelPart LineLoad2D_RightEdge // Group RightEdge // Subtree LineLoad2D")
    lines.append("    Begin SubModelPartNodes")
    for nid in tip_node_ids:
        lines.append(f"{nid:8d}")
    lines.append("    End SubModelPartNodes")
    lines.append("    Begin SubModelPartConditions")
    for cid_ in cond_ids:
        lines.append(f"{cid_:8d}")
    lines.append("    End SubModelPartConditions")
    lines.append("End SubModelPart")
    lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))

    print(f"level {level}: n_x={n_x} n_y={n_y} h_x={h_x:.6f} x_min={x_min:.6f} d_over_h=0.5 nodes={len(all_node_ids)} elems={len(elem_ids_all)} -> {out_path}")


if __name__ == "__main__":
    levels = range(7) if len(sys.argv) < 2 else [int(sys.argv[1])]
    for lvl in levels:
        generate(lvl, f"cook_membrane_sbm_aligned_{lvl}.mdpa")
