import io
import warnings
import pytest
import numpy as np
import qcelemental as qcel
from scipy.spatial.transform import Rotation
from mrtunneling.constants import hbar, au_to_amu
from mrtunneling.bead import Bead
from mrtunneling.ring_polymer import RingPolymer
from mrtunneling.fake_ring_polymer import FakeRingPolymer
from .models import (MorsePairDriver, build_model_ring, model_molecule,
                     MODEL_GEOM, MODEL_SYMBOLS)


def _hco_beads():
    mol = qcel.models.Molecule.from_data({"symbols": ["H", "C", "O"], "geometry": np.eye(3)})
    b1 = Bead(mol)
    b2 = Bead(mol)
    b2.mol = np.array([[0,-1,0],[1,0,0],[0,0,1.2]])
    return [b1, b2]

def test_rp_init():
    rp = RingPolymer(298.15, _hco_beads(), None)
    assert rp.N == 4
    assert np.isclose(rp.beta, 1059.114623)
    assert np.isclose(rp.betaN, 264.7786557)

def test_rp_align_beads():
    rp = RingPolymer(298.15, _hco_beads(), None)
    rp.align_beads()
    aligned_geom = np.array([[ 1.022874692189,  0.022874689785, -0.045749379571],
                             [ 0.022874689785,  1.022874692189, -0.045749379571],
                             [-0.045749379571, -0.045749379571, 1.091498761545]])
    assert np.isclose(rp.beads[1].mol.geometry, aligned_geom).all()


# ---------------------------------------------------------------- helpers
# Independent implementations of the ring polymer potential, written directly
# from the definition, to check RingPolymer against.

def _coords(rp):
    return np.concatenate([b.x for b in rp.beads])

def _spring(rp):
    # spring constant per Cartesian coordinate, m_j / (beta_N hbar)^2
    return rp.beads[0].masses / (rp.betaN**2 * hbar**2)

def _mol_at(x):
    return model_molecule(x.reshape(-1, 3))

def _half_U(rp, driver, x):
    l = len(rp.beads[0])
    xs = x.reshape(-1, l)
    k = _spring(rp)
    U = sum(driver.energy(_mol_at(xb)) for xb in xs)
    U += sum(0.5 * np.sum(k * (xs[b] - xs[b-1])**2) for b in range(1, len(xs)))
    return U

def _half_grad(rp, driver, x):
    l = len(rp.beads[0])
    xs = x.reshape(-1, l)
    k = _spring(rp)
    g = np.array([driver.gradient(_mol_at(xb)).flatten() for xb in xs])
    for b in range(1, len(xs)):
        g[b] += k * (xs[b] - xs[b-1])
        g[b-1] -= k * (xs[b] - xs[b-1])
    return g.flatten()

def _full_ring_hessian_explicit(rp, driver):
    # 2n beads in ring order 0..n-1, (n-1)'..0', closed (bead 2n-1 joins bead 0)
    n, l = len(rp.beads), len(rp.beads[0])
    order = list(range(n)) + list(range(n - 1, -1, -1))
    S = np.diag(_spring(rp))
    H = np.zeros((2*n*l, 2*n*l))
    for k, b in enumerate(order):
        blk = slice(k*l, (k+1)*l)
        H[blk, blk] += driver.hessian(rp.beads[b].mol) + 2 * S
        nxt = slice(((k+1) % (2*n))*l, ((k+1) % (2*n) + 1)*l)
        H[blk, nxt] -= S
        H[nxt, blk] -= S
    # Reorder to RingPolymer.full_hessian's layout: 0..n-1, then 0'..(n-1)'
    ring_pos = list(range(n)) + [2*n - 1 - j for j in range(n)]
    idx = np.concatenate([np.arange(p*l, (p+1)*l) for p in ring_pos])
    return H[np.ix_(idx, idx)]

def _dense_from_band(ab):
    bw, n = ab.shape[0] - 1, ab.shape[1]
    L = np.zeros((n, n))
    for k in range(bw + 1):
        i = np.arange(n - k)
        L[i + k, i] = ab[k, :n - k]
    return L

def _inertia(geom, masses):
    # inertia tensor of one structure about its own center of mass
    c = masses @ geom / masses.sum()
    r = geom - c
    return np.sum(masses * np.sum(r*r, axis=1)) * np.eye(3) - (r.T * masses) @ r


# ------------------------------------------------- potential and derivatives

def test_model_driver_derivatives_are_consistent(model_driver):
    # Sanity check of the test model itself: analytic vs finite differences
    x0 = MODEL_GEOM.flatten() + 0.03
    h = 1e-5
    g_fd = np.zeros_like(x0)
    H_fd = np.zeros((x0.size, x0.size))
    for i in range(x0.size):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += h
        xm[i] -= h
        g_fd[i] = (model_driver.energy(_mol_at(xp)) - model_driver.energy(_mol_at(xm))) / (2*h)
        H_fd[:, i] = (model_driver.gradient(_mol_at(xp)) - model_driver.gradient(_mol_at(xm))).flatten() / (2*h)
    assert np.allclose(model_driver.gradient(_mol_at(x0)).flatten(), g_fd, atol=1e-9)
    assert np.allclose(model_driver.hessian(_mol_at(x0)), H_fd, atol=1e-8)

def test_U_matches_definition(model_rp):
    assert np.isclose(model_rp.U(), _half_U(model_rp, model_rp.task_driver, _coords(model_rp)),
                      rtol=1e-13)
    ref = 0.37
    assert np.isclose(model_rp.U(ref_E=ref), model_rp.U() - ref * len(model_rp.beads))
    assert np.isclose(model_rp.full_U(), 2 * model_rp.U())

def test_gradient_matches_finite_difference(model_rp):
    x0 = _coords(model_rp)
    h = 1e-5
    g_fd = np.array([( _half_U(model_rp, model_rp.task_driver, x0 + h*e)
                     - _half_U(model_rp, model_rp.task_driver, x0 - h*e)) / (2*h)
                     for e in np.eye(x0.size)])
    g = model_rp.gradient()
    assert np.allclose(g, g_fd, rtol=1e-6, atol=1e-8)
    assert np.allclose(g, _half_grad(model_rp, model_rp.task_driver, x0), rtol=1e-12, atol=1e-14)
    assert np.array_equal(model_rp.full_gradient(), np.concatenate([g, g]))

def test_hessian_matches_finite_difference(model_rp):
    x0 = _coords(model_rp)
    h = 1e-5
    H_fd = np.array([(_half_grad(model_rp, model_rp.task_driver, x0 + h*e)
                    - _half_grad(model_rp, model_rp.task_driver, x0 - h*e)) / (2*h)
                     for e in np.eye(x0.size)]).T
    H = model_rp.hessian()
    assert np.allclose(H, H.T, atol=1e-12)
    assert np.allclose(H, H_fd, rtol=1e-6, atol=1e-7)

def test_full_ring_matches_explicit_closed_ring(model_rp):
    with pytest.warns(FutureWarning):
        H_full = model_rp.full_hessian()
    assert np.allclose(H_full, _full_ring_hessian_explicit(model_rp, model_rp.task_driver),
                       rtol=1e-12, atol=1e-12)


# --------------------------------------------------------- banded Hessians

def test_hessian_band_reproduces_hessian(model_rp):
    l = len(model_rp.beads[0])
    ab = model_rp.hessian_band()
    assert ab.shape == (l + 1, len(model_rp.beads) * l)       # bandwidth = 3 * natoms
    assert np.array_equal(_dense_from_band(ab), np.tril(model_rp.hessian()))

def test_hessian_band_mass_weighting_and_end_springs(model_rp):
    l, n = len(model_rp.beads[0]), len(model_rp.beads)
    w = np.concatenate([np.diag(b.Minv) for b in model_rp.beads])
    H = model_rp.hessian()
    assert np.allclose(_dense_from_band(model_rp.hessian_band(mass_weight=True)),
                       np.tril(w[:, None] * H * w[None, :]), rtol=1e-14, atol=1e-16)
    # end_spring_factor adds that many extra springs to the first and last bead only
    extra = _dense_from_band(model_rp.hessian_band(end_spring_factor=2.0)) - np.tril(H)
    expected = np.zeros(n * l)
    expected[:l] = expected[-l:] = 2.0 * _spring(model_rp)
    assert np.allclose(extra, np.diag(expected))

def test_full_hessian_eigenvalues_match_dense(model_rp):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        dense = np.linalg.eigvalsh(model_rp.mw_full_hess())
    banded = model_rp.mw_full_hess_eigenvalues()
    assert banded.shape == dense.shape
    assert np.allclose(banded, dense, rtol=1e-10, atol=1e-13 * np.abs(dense).max())

def test_dense_full_hessians_are_deprecated(model_rp):
    with pytest.warns(FutureWarning, match="mw_full_hess_eigenvalues"):
        model_rp.full_hessian()
    with pytest.warns(FutureWarning, match="mw_full_hess_eigenvalues") as record:
        model_rp.mw_full_hess()
    assert len(record) == 1   # mw_full_hess does not warn again for full_hessian


# ------------------------------------------------ center of mass / inertia

def test_collapsed_ring_matches_single_structure():
    rp = build_model_ring(n=5, identical=True, der_lvl=None)
    m = rp.atom_masses()
    assert np.allclose(m, np.asarray(rp.beads[0].mol.masses) / au_to_amu)
    I1 = _inertia(MODEL_GEOM, m)
    assert np.allclose(rp.com(), m @ MODEL_GEOM / m.sum())
    assert np.allclose(rp.moit(), rp.N * I1)            # all N beads of the full ring
    fake = FakeRingPolymer(rp, rp.beads[0])
    assert fake.N == rp.N
    assert np.allclose(fake.com(), rp.com())
    assert np.allclose(fake.moit(), rp.moit())

def test_moit_is_full_ring_sum_about_common_com(model_rp):
    m = model_rp.atom_masses()
    geoms = model_rp.full_ring_geometries()
    assert len(geoms) == model_rp.N
    assert all(np.array_equal(a, b) for a, b in zip(geoms[:len(model_rp.beads)], geoms[::-1]))
    c = sum(m @ g for g in geoms) / (len(geoms) * m.sum())
    I = sum(np.sum(m * np.sum((g - c)**2, axis=1)) * np.eye(3) - ((g - c).T * m) @ (g - c)
            for g in geoms)
    assert np.allclose(model_rp.com(), c)
    assert np.allclose(model_rp.moit(), I)

def test_com_and_moit_transform_with_rigid_motions(model_rp):
    I0, c0 = model_rp.moit(), model_rp.com()
    R = Rotation.from_euler("zyx", [0.3, -1.1, 0.7]).as_matrix()
    t = np.array([1.5, -0.4, 2.2])
    for b in model_rp.beads:
        b.mol = b.mol.geometry @ R.T + t
    assert np.allclose(model_rp.com(), R @ c0 + t)
    assert np.allclose(model_rp.moit(), R @ I0 @ R.T)


# ------------------------------------------------------ bead bookkeeping

def test_evaluate_all_beads_levels_and_caching():
    rp = build_model_ring(n=4, der_lvl=None)
    d = rp.task_driver
    rp.evaluate_all_beads(der_lvl=0)
    assert (d.n_energy, d.n_gradient, d.n_hessian) == (4, 0, 0)
    assert all(b.has_V and not b.has_grad and not b.has_hess for b in rp.beads)
    rp.evaluate_all_beads(der_lvl=1)
    assert (d.n_energy, d.n_gradient, d.n_hessian) == (4, 4, 0)   # energies reused
    rp.evaluate_all_beads(der_lvl=2)
    assert (d.n_energy, d.n_gradient, d.n_hessian) == (4, 4, 4)
    assert all(b.has_hess and b.exact_hessian for b in rp.beads)
    rp.evaluate_all_beads(der_lvl=2)
    assert d.n_hessian == 4                                        # exact Hessians reused

def test_evaluate_all_beads_hessian_update():
    rp = build_model_ring(n=3, der_lvl=2)
    d = rp.task_driver
    for b in rp.beads:
        b.update(b.mol.geometry + 0.01)
    rp.evaluate_all_beads(der_lvl=1, update_hess=True)
    assert d.n_hessian == 3                                        # no new exact Hessians
    for b in rp.beads:
        assert b.has_hess and not b.exact_hessian
        assert np.array_equal(b.hessian, b.update_hessian(b.mol))

def test_evaluate_all_beads_rejects_bad_level():
    rp = build_model_ring(n=2, der_lvl=None)
    with pytest.raises(ValueError):
        rp.evaluate_all_beads(der_lvl=3)

@pytest.mark.parametrize("transient", [False, True])
def test_evaluate_all_beads_progress_output(capsys, transient):
    rp = build_model_ring(n=7, der_lvl=None)
    capsys.readouterr()
    rp.evaluate_all_beads(der_lvl=2, transient=transient)
    out = capsys.readouterr().out
    if transient:
        assert out == ""
    else:
        assert out.count("\n") == 1
        assert "Evaluating 7 beads (E, grad, Hess)" in out and "[" + "#"*20 + "] 100%" in out

def test_align_beads_warns_when_overwriting_data(model_rp):
    distances = [np.linalg.norm(b.mol.geometry[:, None] - b.mol.geometry[None], axis=-1)
                 for b in model_rp.beads]
    with pytest.warns(UserWarning, match="overwrite"):
        model_rp.align_beads()
    for b, d in zip(model_rp.beads, distances):       # alignment is a rigid motion
        assert np.allclose(np.linalg.norm(b.mol.geometry[:, None] - b.mol.geometry[None], axis=-1), d)

def test_double_beads():
    # Beads evenly spaced on a straight line: the cubic spline is exact, so the
    # new beads sit at the midpoints
    n = 5
    step = 0.02 * np.arange(12).reshape(4, 3) / 12.0
    beads = [Bead(model_molecule(MODEL_GEOM + b * step)) for b in range(n)]
    rp = RingPolymer(250.0, beads, MorsePairDriver(len(MODEL_SYMBOLS)))
    rp.evaluate_all_beads(der_lvl=2)
    originals = list(rp.beads)
    rp.double_beads()
    assert len(rp.beads) == 2*n - 1
    assert rp.N == 2 * len(rp.beads) and np.isclose(rp.betaN, rp.beta / rp.N)
    assert rp.beads[0::2] == originals                       # same Bead objects kept
    for k in range(n - 1):
        new = rp.beads[2*k + 1]
        assert np.allclose(new.mol.geometry, MODEL_GEOM + (k + 0.5) * step, atol=1e-12)
        assert new.has_hess and not new.exact_hessian and not new.has_V
        assert new.hessian.shape == (12, 12)
