"""Thin patch diagnostic: Strong conforming on the SBM background mesh, surrogate-boundary nodes snapped radially to the rim.
# 2026-12-09 review (thin cut shells), output: results/patch_snapped_<bc>_t0.001_ref7.json
Same interior triangles as SBM -> separates background-mesh (membrane locking / pattern) error from SBM boundary error."""
import os, sys, math, json
D = "/home/aristio/Simulations/SBM_Shell_paper/SBM_Shell_inputs/simulations/5_2_2_cylindrical_patch"
sys.path.insert(0, D); os.chdir(D)
import numpy as np
from scipy.interpolate import LinearNDInterpolator
import KratosMultiphysics as KM
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import StructuralMechanicsAnalysis
import run_cylindrical_patch as rp
import cylindrical_patch_setup as pc
cc = pc.cc
bc = sys.argv[1]; levels = [int(v) for v in sys.argv[2].split(",")]
rd = np.load(os.path.join(pc.HERE, "results", f"ref_{bc}{pc.TTAG}{pc.REFTAG}.npz"))
ref = LinearNDInterpolator(np.column_stack([rd["s"], rd["y"]]), rd["uz"])
SCR = pc.HERE
out = []
for lvl in levels:
    nodes, tris, h = cc.background_mesh(lvl)
    r = np.array([math.hypot(*p) for p in nodes])
    keep = [t for t in tris if all(r[i] < pc.RHO for i in t)]
    from collections import Counter
    ec = Counter(tuple(sorted(e)) for t in keep for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    bnd = sorted({i for e, n in ec.items() if n == 1 for i in e})
    used = sorted({i for t in keep for i in t}); new = {o: k for k, o in enumerate(used)}
    pts = []
    for o in used:
        s, y = nodes[o]
        if o in set(bnd):
            f = pc.RHO / r[o]; s, y = s * f, y * f
        pts.append(pc.to_3d(s, y))
    tr = [tuple(new[i] for i in t) for t in keep]
    # inverted / degenerate check in the parameter plane
    P = np.array([[pc.to_param(*p)[0], pc.to_param(*p)[1]] for p in pts])
    areas = [0.5*((P[b]-P[a])[0]*(P[c]-P[a])[1]-(P[b]-P[a])[1]*(P[c]-P[a])[0]) for a, b, c in tr]
    mesh = os.path.join(SCR, f"patch_snap_{lvl}")
    cc._write_mdpa(mesh + ".mdpa", pts, tr, "ShellThickElementCorotational3D3N", boundary_nodes=[new[i] for i in bnd])
    mat = os.path.join(SCR, f"mat_snap_{bc}_{lvl}.json"); rp.write_materials(mat)

    class Stage(StructuralMechanicsAnalysis):
        def ApplyBoundaryConditions(self):
            super().ApplyBoundaryConditions()
            mp = self._GetSolver().GetComputingModelPart()
            fixed = [KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z]
            if bc == "clamped":
                fixed += [KM.ROTATION_X, KM.ROTATION_Y, KM.ROTATION_Z]
            for node in mp.GetSubModelPart("Rim").Nodes:
                for var in fixed:
                    node.Fix(var); node.SetSolutionStepValue(var, 0, 0.0)
    sim = Stage(KM.Model(), rp.parameters("bodyfitted", mesh, mat)); sim.Run()
    err = rp.l2_error(sim._GetSolver().GetComputingModelPart(), False, ref)
    out.append((h, err))
    print(f"[snap {bc}] level {lvl} h={h:.5f} min_area/h^2={min(areas)/h**2:.3f} L2={err:.4e}", flush=True)
    os.remove(mat); os.remove(mesh + ".mdpa")
print("rates", [round(math.log(out[i][1]/out[i+1][1])/math.log(out[i][0]/out[i+1][0]), 3) for i in range(len(out)-1)])
with open(os.path.join(pc.HERE, "results", f"patch_snapped_{'clamped' if 'snapped' == 'drillfree' else bc}{pc.TTAG}{pc.REFTAG}.json"), "w") as fh:
    json.dump({"h": [o[0] for o in out], "errs": [o[1] for o in out]}, fh, indent=2)
