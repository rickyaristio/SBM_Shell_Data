"""
Nodal closest-point directions for iGap-SBM (Collins et al. 2026, Fig. 3: distance vector d_a per surrogate node).

Since 2026-12-04 the shell element uses, for iGap (SBM_FORMULATION_TYPE 2), the per-node construction
M(x~_a) = x~_a + DISTANCE_a * n_a by default, with n_a the outward closest-point direction given as the
non-historical nodal NORMAL; a missing NORMAL is an error.

install() wraps StructuralMechanicsAnalysis.Initialize: after the driver's own Initialize (which sets DISTANCE in its
ModifyInitialGeometry from an analytic level set phi of the node coordinates), it evaluates that same phi at
x +- delta e_k by moving all nodes, calling the stage's ModifyInitialGeometry again and reading DISTANCE, and sets
NORMAL = -grad(phi) / |grad(phi)| (phi > 0 inside, so -grad(phi) points to the true boundary). Coordinates and
DISTANCE are restored bit-for-bit. The element projects NORMAL onto its plane, so for a surface distance the
result is the in-surface closest-point direction. For a linear phi (x, y, ...) this reproduces the old per-element
direction exactly.
"""
import numpy as np


def install(delta_rel=1.0e-6):
    import KratosMultiphysics as KM
    from KratosMultiphysics.StructuralMechanicsApplication import structural_mechanics_analysis as sma
    original = sma.StructuralMechanicsAnalysis.Initialize

    def initialize(self):
        original(self)
        mp = self._GetSolver().GetComputingModelPart()
        nodes = list(mp.Nodes)
        x0 = np.array([[n.X, n.Y, n.Z] for n in nodes])
        d0 = [n.GetSolutionStepValue(KM.DISTANCE) for n in nodes]
        delta = delta_rel * max(float(np.ptp(x0, axis=0).max()), 1.0e-12)
        grad = np.zeros_like(x0)
        for k in range(3):
            phi = []
            for sign in (1.0, -1.0):
                for n, x in zip(nodes, x0):
                    xk = x.copy(); xk[k] += sign * delta
                    n.X, n.Y, n.Z = xk
                self.ModifyInitialGeometry()
                phi.append(np.array([n.GetSolutionStepValue(KM.DISTANCE) for n in nodes]))
            grad[:, k] = (phi[0] - phi[1]) / (2.0 * delta)
        for n, x, d in zip(nodes, x0, d0):           # restore exactly
            n.X, n.Y, n.Z = x
            n.SetSolutionStepValue(KM.DISTANCE, 0, d)
        assert all(n.X == x[0] and n.Y == x[1] and n.Z == x[2] for n, x in zip(nodes, x0))
        norms = np.linalg.norm(grad, axis=1)
        bad = int(np.sum(norms == 0.0))
        for n, g, gn in zip(nodes, grad, norms):
            if gn > 0.0:
                n.SetValue(KM.NORMAL, list(-g / gn))
        print(f"[igap_nodal_normals] NORMAL = -grad(phi) set on {len(nodes) - bad}/{len(nodes)} nodes "
              f"(delta = {delta:.2e})", flush=True)

    sma.StructuralMechanicsAnalysis.Initialize = initialize
