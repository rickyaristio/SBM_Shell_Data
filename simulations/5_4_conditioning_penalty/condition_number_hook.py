"""Condition number of the assembled system matrix on the free, coupled DOFs (hooked into every Finalize)."""
import os
import numpy as np
import KratosMultiphysics as KM
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from KratosMultiphysics.scipy_conversion_tools import to_csr
from KratosMultiphysics.StructuralMechanicsApplication import structural_mechanics_analysis as sma

VARS = (KM.DISPLACEMENT_X, KM.DISPLACEMENT_Y, KM.DISPLACEMENT_Z, KM.ROTATION_X, KM.ROTATION_Y, KM.ROTATION_Z)
RECORDS = []


def sigma_extremes(A):
    """Largest and smallest singular value of a sparse square matrix (Lanczos on A^T A and on its inverse)."""
    n = A.shape[0]
    At = A.T.tocsr()
    smax2 = eigsh(LinearOperator((n, n), matvec=lambda v: At @ (A @ v), dtype=float), k=1, which="LM", tol=1e-4,
                  return_eigenvectors=False, maxiter=20000)[0]
    lu = splu(A.tocsc())
    inv2 = eigsh(LinearOperator((n, n), matvec=lambda v: lu.solve(lu.solve(v, trans="T")), dtype=float), k=1, which="LM",
                 tol=1e-4, return_eigenvectors=False, maxiter=20000)[0]
    return float(np.sqrt(smax2)), float(1.0 / np.sqrt(inv2))


def condition(sim):
    A = to_csr(sim._GetSolver()._GetSolutionStrategy().GetSystemMatrix()).tocsr()
    free = np.zeros(A.shape[0], bool)
    for nd in sim._GetSolver().GetComputingModelPart().GetRootModelPart().Nodes:
        for var in VARS:
            if nd.HasDofFor(var):
                d = nd.GetDof(var)
                if d.EquationId < A.shape[0] and not d.IsFixed():
                    free[d.EquationId] = True
    A = A[free][:, free]
    off = A - sp.diags(A.diagonal())
    off.eliminate_zeros()
    coupled = np.asarray(np.abs(off).sum(axis=1)).ravel() > 0.0     # inactive nodes are decoupled rows
    n_dec = int((~coupled).sum())
    A = A[coupled][:, coupled].tocsr()
    smax, smin = sigma_extremes(A)
    d = np.abs(A.diagonal())
    S = sp.diags(1.0 / np.sqrt(np.where(d > 0.0, d, 1.0)))
    B = (S @ A @ S).tocsr()
    bmax, bmin = sigma_extremes(B)
    return {"n": A.shape[0], "decoupled": n_dec, "kappa": smax / smin, "kappa_scaled": bmax / bmin, "smax": smax, "smin": smin}


def install():
    original = sma.StructuralMechanicsAnalysis.Finalize

    def finalize(self):
        try:
            RECORDS.append(condition(self))
        except Exception as exc:
            RECORDS.append({"error": str(exc)})
        original(self)

    sma.StructuralMechanicsAnalysis.Finalize = finalize

    # COND_T (2026-12-09, review 5): thin-shell conditioning, overrides THICKNESS of every property before the elements
    # are initialized; outputs get the suffix TSUF
    if os.environ.get("COND_T"):
        t_over = float(os.environ["COND_T"])
        orig_mip = sma.StructuralMechanicsAnalysis.ModifyInitialProperties

        def modify_initial_properties(self):
            orig_mip(self)
            for prop in self._GetSolver().GetComputingModelPart().GetRootModelPart().Properties:
                if prop.Has(KM.THICKNESS):
                    prop.SetValue(KM.THICKNESS, t_over)

        sma.StructuralMechanicsAnalysis.ModifyInitialProperties = modify_initial_properties


TSUF = f"_t{float(os.environ['COND_T']):g}" if os.environ.get("COND_T") else ""
