"""Unstructured background meshes for the immersed circular plate (review 2026-12-11): the square [-A_BOX, A_BOX]^2
meshed by gmsh (Frontal-Delaunay, no symmetry) with the nominal size h = 2 A_BOX / (8 2^l) of the structured levels.
Writes circle_sbm_<l>.mdpa next to this script; use with CIRCLE_MESH_DIR=<this dir> run_circular_plate.py ...
Usage: python3 make_unstructured_meshes.py 0 1 2 3 4 5"""
import os, sys, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import circular_plate_setup as cc

for lvl in map(int, sys.argv[1:]):
    h = 2.0 * cc.A_BOX / (8 * 2 ** lvl)
    a = cc.A_BOX
    geo = os.path.join(HERE, f"bg_{lvl}.geo"); msh = os.path.join(HERE, f"bg_{lvl}.msh")
    open(geo, "w").write(f"""h = {h};
Point(1) = {{{-a}, {-a}, 0, h}}; Point(2) = {{{a}, {-a}, 0, h}}; Point(3) = {{{a}, {a}, 0, h}}; Point(4) = {{{-a}, {a}, 0, h}};
Line(1) = {{1, 2}}; Line(2) = {{2, 3}}; Line(3) = {{3, 4}}; Line(4) = {{4, 1}};
Curve Loop(1) = {{1, 2, 3, 4}}; Plane Surface(1) = {{1}};
Physical Surface(1) = {{1}};
Mesh.Algorithm = 6; Mesh.RandomSeed = 0.37; Mesh.Smoothing = 5;
""")
    subprocess.run(["gmsh", "-2", "-format", "msh2", "-o", msh, geo], check=True, capture_output=True)
    lines = open(msh).read().split("\n")
    i = lines.index("$Nodes"); n = int(lines[i + 1])
    ids, xy = [], []
    for l in lines[i + 2:i + 2 + n]:
        p = l.split(); ids.append(int(p[0])); xy.append((float(p[1]), float(p[2])))
    pos = {k: j for j, k in enumerate(ids)}
    i = lines.index("$Elements"); m = int(lines[i + 1]); tris = []
    for l in lines[i + 2:i + 2 + m]:
        p = l.split()
        if p[1] == "2":
            ntag = int(p[2]); a_, b_, c_ = (pos[int(x)] for x in p[3 + ntag:6 + ntag])
            (x1, y1), (x2, y2), (x3, y3) = xy[a_], xy[b_], xy[c_]
            if (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1) < 0: b_, c_ = c_, b_   # counter-clockwise
            tris.append((a_, b_, c_))
    cc._write_mdpa(os.path.join(HERE, f"circle_sbm_{lvl}.mdpa"), xy, tris, "ShellThickCorotationalShiftedBoundaryElement3D3N")
    print(f"level {lvl}: {len(tris)} triangles (structured: {2 * (8 * 2 ** lvl) ** 2}), h = {h:.5f}", flush=True)
