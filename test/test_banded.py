import numpy as np
import pytest

from mrtunneling.banded import (lower_to_general_band, solve_shifted,
                                lowest_eigenpairs, all_eigenvalues)


def block_tridiagonal(n_blocks, l, seed=0):
    """Random symmetric matrix with full l x l diagonal blocks and diagonal
    off-diagonal blocks (the ring-polymer Hessian structure, bandwidth l)."""
    rng = np.random.default_rng(seed)
    n = n_blocks * l
    H = np.zeros((n, n))
    for b in range(n_blocks):
        A = rng.standard_normal((l, l))
        H[b*l:(b+1)*l, b*l:(b+1)*l] = A + A.T
        if b < n_blocks - 1:
            s = -np.abs(rng.standard_normal(l)) - 0.5
            H[(b+1)*l:(b+2)*l, b*l:(b+1)*l] = np.diag(s)
            H[b*l:(b+1)*l, (b+1)*l:(b+2)*l] = np.diag(s)
    return H

def to_lower_band(H, bw):
    n = H.shape[0]
    ab = np.zeros((bw + 1, n))
    for k in range(bw + 1):
        ab[k, :n - k] = np.diagonal(H, -k)
    return ab

def from_general_band(G, bw):
    n = G.shape[1]
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(max(0, i - bw), min(n, i + bw + 1)):
            H[i, j] = G[bw + i - j, j]
    return H


@pytest.fixture(params=[(1, 3), (4, 3), (7, 6)], ids=["1x3", "4x3", "7x6"])
def banded(request):
    n_blocks, l = request.param
    H = block_tridiagonal(n_blocks, l, seed=n_blocks)
    return H, to_lower_band(H, l)


def test_lower_to_general_band_round_trip(banded):
    H, ab = banded
    bw = ab.shape[0] - 1
    assert np.array_equal(from_general_band(lower_to_general_band(ab), bw), H)

def test_solve_shifted_matches_dense(banded):
    H, ab = banded
    rng = np.random.default_rng(1)
    rhs = rng.standard_normal(H.shape[0])
    ev = np.linalg.eigvalsh(H)
    for shift in (ev[0] - 0.3, 0.5 * (ev[0] + ev[1]), ev[-1] + 1.0): # indefinite included
        x = solve_shifted(ab, shift, rhs)
        assert np.allclose(x, np.linalg.solve(shift * np.eye(H.shape[0]) - H, rhs),
                           rtol=1e-9, atol=1e-11)

def test_all_eigenvalues_matches_dense(banded):
    H, ab = banded
    assert np.allclose(all_eigenvalues(ab), np.linalg.eigvalsh(H), atol=1e-12)

def test_lowest_eigenpairs_matches_dense(banded):
    H, ab = banded
    if H.shape[0] < 3:
        pytest.skip("needs at least three eigenvalues")
    ev, V = np.linalg.eigh(H)
    evals, vecs = lowest_eigenpairs(ab, k=2, vec_index=(0, 1))
    assert np.allclose(evals, ev[:2], atol=1e-12)
    for i in (0, 1):
        v = vecs[i]
        assert np.isclose(np.linalg.norm(v), 1.0)
        assert np.isclose(abs(v @ V[:, i]), 1.0, atol=1e-8)
        assert np.linalg.norm(H @ v - evals[i] * v) < 1e-8 * max(1.0, abs(evals[i]))

def test_lowest_eigenpairs_is_deterministic(banded):
    H, ab = banded
    e1, v1 = lowest_eigenpairs(ab, k=1, vec_index=(0,))
    e2, v2 = lowest_eigenpairs(ab, k=1, vec_index=(0,))
    assert np.array_equal(e1, e2) and np.array_equal(v1[0], v2[0])
