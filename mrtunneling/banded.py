"""
Banded linear algebra for ring-polymer Hessians.

The half ring-polymer Hessian is block tridiagonal: each bead contributes a
full (l x l) block on the diagonal (l = 3 * natoms) and the spring coupling
between neighbouring beads is a diagonal matrix at an offset of exactly l.
It therefore fits in symmetric band storage with bandwidth l, and the
operations the optimizer and the partition functions need (a few lowest
eigenvalues, all eigenvalues, linear solves) cost O(n_beads) memory instead
of O(n_beads^2), and roughly O(n_beads) time instead of O(n_beads^3).

Band storage convention (LAPACK / scipy.linalg.eig_banded with lower=True):
    ab[k, j] = H[j + k, j],   k = 0 .. bandwidth
"""
import numpy as np
import scipy.linalg as sl


def lower_to_general_band(ab:np.ndarray) -> np.ndarray:
    """
        Convert symmetric lower-band storage to the general (l, u) band storage
        used by scipy.linalg.solve_banded, with l = u = bandwidth.
    """
    bw, n = ab.shape[0] - 1, ab.shape[1]
    out = np.zeros((2*bw + 1, n))
    for k in range(bw + 1):
        out[bw + k, :n - k] = ab[k, :n - k]   # H[j+k, j]
        out[bw - k, k:] = ab[k, :n - k]       # H[j-k, j] = H[j, j-k]
    return out


def solve_shifted(ab:np.ndarray, shift:float, rhs:np.ndarray) -> np.ndarray:
    """
        Solve (shift * I - H) x = rhs for symmetric banded H given in
        lower-band storage. (shift * I - H) may be indefinite, so this uses a
        general banded LU solve rather than a Cholesky factorization.
    """
    bw = ab.shape[0] - 1
    A = -lower_to_general_band(ab)
    A[bw] += shift
    return sl.solve_banded((bw, bw), A, rhs)


def lowest_eigenpairs(ab:np.ndarray, k:int=2, vec_index:tuple=(0,),
                      tol:float=1e-14, max_iter:int=50) -> tuple[np.ndarray, dict]:
    """
        Lowest k eigenvalues of a symmetric banded matrix, plus eigenvectors for
        the indices in vec_index (each < k).

        Eigenvalues come from eig_banded with eigvals_only=True. Asking
        eig_banded for eigenvectors makes LAPACK accumulate the full n x n
        transformation, which is slower than a dense eigh, so eigenvectors are
        found by shifted inverse iteration with banded LU solves instead. The
        shift sits just below the target eigenvalue, at 0.1% of the distance to
        its nearest neighbouring eigenvalue (one extra eigenvalue is computed so
        that distance is known for the last index too), so each iteration
        suppresses other components by ~1e-3. Iteration stops when successive
        vectors agree to tol (1 - |x_new . x_old| < tol) or after max_iter.

        Returns (evals, {index: unit eigenvector}).
    """
    n = ab.shape[1]
    n_eval = min(k + 1, n)
    evals_ext = sl.eig_banded(ab, lower=True, eigvals_only=True,
                              select='i', select_range=(0, n_eval - 1))
    evals = evals_ext[:k]
    bw = ab.shape[0] - 1
    general = lower_to_general_band(ab)
    rng = np.random.default_rng(0)
    vecs = {}
    for i in vec_index:
        if not 0 <= i < k:
            raise ValueError(f"vec_index {i} outside the {k} computed eigenvalues")
        gaps = [abs(evals_ext[j] - evals_ext[i]) for j in (i - 1, i + 1) if 0 <= j < n_eval]
        gap = min(gaps) if gaps else 1.0
        gap = max(gap, 1e-8 * max(1.0, abs(evals_ext[i])))
        sigma = evals_ext[i] - 1e-3 * gap
        shifted = general.copy()
        shifted[bw] -= sigma
        x = rng.standard_normal(n)
        x /= np.linalg.norm(x)
        for _ in range(max_iter):
            y = sl.solve_banded((bw, bw), shifted, x)
            y /= np.linalg.norm(y)
            converged = 1.0 - abs(y @ x) < tol
            x = y
            if converged:
                break
        vecs[i] = x
    return evals, vecs


def all_eigenvalues(ab:np.ndarray) -> np.ndarray:
    """ All eigenvalues of a symmetric banded matrix, ascending. """
    return sl.eig_banded(ab, lower=True, eigvals_only=True)
