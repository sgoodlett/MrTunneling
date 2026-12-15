import warnings
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mrtunneling import partition_functions as pf
from mrtunneling.constants import hbar, au_to_amu, freq_to_hartree
from mrtunneling.bead import Bead
from mrtunneling.fake_ring_polymer import FakeRingPolymer
from mrtunneling.ring_polymer import RingPolymer
from mrtunneling.opt_rate import _print_kappa_summary
from .models import build_model_ring, model_molecule, MODEL_GEOM, IPI_KAPPA_CBE

# kappa of the CH5 fixture (16 half-ring beads, N = 32, 300 K). Not converged
# in N; the converged value is checked against the literature in test_regression_ch5.py.
# Compared with rtol 1e-7: the fixture only has XYZ files, which read_state
# reads with geometries rounded to 1e-8 bohr, and that moves kappa by 2.6e-8
# relative (9.9138706 vs 9.9138703 in memory).
KAPPA_CH5_FIXTURE = 9.913870332303


def _inertia(geom, m):
    c = m @ geom / m.sum()
    r = geom - c
    return np.sum(m * np.sum(r*r, axis=1)) * np.eye(3) - (r.T * m) @ r

def _bead_with_frequencies(omegas, seed=0):
    """Bead whose Hessian has exactly the (signed) frequencies omegas, in
    Hartree, as proc_Hess reports them."""
    b = Bead(model_molecule())
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    lam = np.sign(omegas) * (np.asarray(omegas) / freq_to_hartree)**2
    sqm = np.repeat(np.sqrt(np.asarray(b.mol.masses)), 3)
    b._hess = sqm[:, None] * (Q @ np.diag(lam) @ Q.T) * sqm[None, :]
    b.has_hess = True
    return b

POSITIVE_OMEGAS = np.array([0.002, 0.005, 0.008, 0.012, 0.015, 0.018])  # Hartree


# ---------------------------------------------------- translation / rotation

@pytest.mark.parametrize("N", [2, 32, 1000])
def test_trans_pfxn_is_physical_and_N_independent(N):
    ref = build_model_ring(n=3, der_lvl=None)
    fake = FakeRingPolymer(ref, ref.beads[0])
    fake.update_beadN(N)
    M = np.sum(ref.beads[0].mol.masses) / au_to_amu
    assert np.isclose(pf.trans_pfxn(fake), (M / (2*np.pi*fake.beta*hbar**2))**1.5, rtol=1e-12)

@pytest.mark.parametrize("N", [2, 32, 1000])
def test_rot_pfxn_is_physical_and_N_independent(N):
    ref = build_model_ring(n=3, der_lvl=None)
    fake = FakeRingPolymer(ref, ref.beads[0])
    fake.update_beadN(N)
    I1 = _inertia(np.asarray(ref.beads[0].mol.geometry), ref.atom_masses())
    expected = np.sqrt(8*np.pi*np.linalg.det(I1) / (fake.beta**3 * hbar**6))
    assert np.isclose(pf.rot_pfxn(fake), expected, rtol=1e-12)

def test_collapsed_ring_polymer_matches_single_structure_pfxns():
    # A ring polymer with every bead at one structure must give the same
    # translational and rotational partition functions as FakeRingPolymer
    rp = build_model_ring(n=6, identical=True, der_lvl=None)
    fake = FakeRingPolymer(rp, rp.beads[0])
    assert np.isclose(pf.trans_pfxn(rp), pf.trans_pfxn(fake), rtol=1e-12)
    assert np.isclose(pf.rot_pfxn(rp), pf.rot_pfxn(fake), rtol=1e-12)


# ------------------------------------------------------- vibrations (TS/R)

@pytest.mark.parametrize("N", [2, 8, 64])
def test_vib_pfxn_R_equals_ring_polymer_normal_mode_product(N):
    # Free-ring-polymer normal modes: omega_l = 2 sin(pi l / N) / (beta_N hbar)
    ref = build_model_ring(n=3, T=250.0, der_lvl=None)
    fake = FakeRingPolymer(ref, _bead_with_frequencies(np.r_[np.zeros(6), POSITIVE_OMEGAS]))
    fake.update_beadN(N)
    bN = fake.betaN
    omega_l = 2.0 * np.sin(np.pi * np.arange(N) / N) / (bN * hbar)
    log_expected = -np.sum(np.log(bN * hbar * np.sqrt(POSITIVE_OMEGAS[:, None]**2 + omega_l[None, :]**2)))
    assert np.isclose(np.log(pf.vib_pfxn_R(fake, n_ignore=6)), log_expected, rtol=1e-11)

def test_vib_pfxn_R_tends_to_quantum_harmonic_oscillator():
    ref = build_model_ring(n=3, T=250.0, der_lvl=None)
    fake = FakeRingPolymer(ref, _bead_with_frequencies(np.r_[np.zeros(6), POSITIVE_OMEGAS]))
    fake.update_beadN(20000)
    expected = np.prod(1.0 / (2.0 * np.sinh(0.5 * fake.beta * hbar * POSITIVE_OMEGAS)))
    assert np.isclose(pf.vib_pfxn_R(fake, n_ignore=6), expected, rtol=1e-5)

def test_vib_pfxn_R_skips_imaginary_mode_at_ts():
    ref = build_model_ring(n=3, T=250.0, der_lvl=None)
    omegas = np.r_[-0.007, np.zeros(6), POSITIVE_OMEGAS[:5]]
    ts = FakeRingPolymer(ref, _bead_with_frequencies(omegas))
    plain = FakeRingPolymer(ref, _bead_with_frequencies(np.r_[np.zeros(7), POSITIVE_OMEGAS[:5]]))
    assert np.isclose(pf.vib_pfxn_R(ts, n_ignore=7), pf.vib_pfxn_R(plain, n_ignore=7), rtol=1e-12)


# --------------------------------------------- instanton Hessian analysis

def test_analyze_hessian_on_instanton(ch5):
    inst, _ = ch5
    ev = inst.mw_full_hess_eigenvalues()
    assert np.sum(np.isclose(ev, 0.0, atol=1e-7)) == 7      # 3 trans + 3 rot + 1 cyclic
    assert np.sum(ev < -1e-7) == 1                           # one unstable mode
    etas = pf.analyze_hessian(inst)
    assert etas.shape == (inst.N * len(inst.beads[0]) - 7,)
    with pytest.warns(FutureWarning):
        etas_dense = pf.analyze_hessian_dense(inst)
    assert np.allclose(etas, etas_dense, rtol=1e-8)

def test_analyze_hessian_rejects_wrong_negative_mode_count(model_rp, monkeypatch):
    ev = np.r_[-2.0, -1.0, np.zeros(7), np.linspace(1, 2, 20)]
    monkeypatch.setattr(model_rp, "mw_full_hess_eigenvalues", lambda: ev)
    with pytest.raises(ValueError, match="negative"):
        pf.analyze_hessian(model_rp)

def test_analyze_hessian_warns_on_wrong_zero_mode_count(model_rp, monkeypatch):
    ev = np.r_[-1.0, np.zeros(6), np.linspace(1, 2, 20)]
    monkeypatch.setattr(model_rp, "mw_full_hess_eigenvalues", lambda: ev)
    with pytest.warns(UserWarning, match="Expected 7 zero modes.*found 6"):
        etas = pf.analyze_hessian(model_rp)
    assert np.allclose(etas, np.sqrt(np.abs(np.r_[-1.0, np.linspace(1, 2, 20)])))

def test_vib_pfxn_inst_matches_richardson_formula(ch5):
    # Q_vib = N^7 sqrt(2 pi B_N / (beta_N hbar^2)) prod' 1 / (beta_N hbar |eta|),
    # with B_N summed over all N springs of the closed full ring polymer
    inst, _ = ch5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ev = np.linalg.eigvalsh(inst.mw_full_hess())
    etas = np.sqrt(np.abs(ev[~np.isclose(ev, 0.0, atol=1e-7)]))
    ring = [b.x for b in inst.beads] + [b.x for b in inst.beads[::-1]]
    m = inst.beads[0].masses
    B_N = sum(np.sum(m * (ring[(k + 1) % inst.N] - ring[k])**2) for k in range(inst.N))
    bN = inst.betaN
    log_expected = (-np.sum(np.log(bN * hbar * etas)) + 0.5 * np.log(2*np.pi*B_N / (bN * hbar**2))
                    + 7 * np.log(inst.N))
    assert np.isclose(np.log(pf.vib_pfxn_inst(inst)), log_expected, rtol=1e-10)


# ------------------------------------------------------------------- kappa

def test_kappa_ch5_fixture(ch5):
    inst, ts = ch5
    k = pf.kappa(inst, FakeRingPolymer(inst, ts))
    assert np.isclose(k, KAPPA_CH5_FIXTURE, rtol=1e-7)
    # N = 32 is not converged, but already within 2% of the published value
    assert abs(k / IPI_KAPPA_CBE[300.0] - 1) < 0.02

def test_kappa_independent_of_energy_zero(ch5):
    inst, ts = ch5
    k0 = pf.kappa(inst, FakeRingPolymer(inst, ts))
    for b in inst.beads + [ts]:
        b._V += 0.37
    assert np.isclose(pf.kappa(inst, FakeRingPolymer(inst, ts)), k0, rtol=1e-9)

def test_kappa_invariant_under_rigid_motion(ch5):
    inst, ts = ch5
    k0 = pf.kappa(inst, FakeRingPolymer(inst, ts))
    R = Rotation.from_euler("xyz", [0.4, -0.9, 2.1]).as_matrix()
    t = np.array([3.0, -1.0, 0.5])
    big_R = np.kron(np.eye(6), R)
    for b in inst.beads + [ts]:
        b._mol = b._mol.copy(update={"geometry": b._mol.geometry @ R.T + t})
        b._grad = big_R @ b._grad
        b._hess = big_R @ b._hess @ big_R.T
    assert np.isclose(pf.kappa(inst, FakeRingPolymer(inst, ts)), k0, rtol=1e-8)


# ------------------------------------------------------------- reporting

def test_kappa_summary_table(capsys):
    _print_kappa_summary([(16, 32, 9.913857), (31, 62, 9.7018), (61, 122, 9.711437)])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "kappa vs. number of beads"
    assert lines[2].split() == ["16", "32", "9.913857e+00", "-"]
    assert lines[3].split()[:3] == ["31", "62", "9.701800e+00"]
    assert np.isclose(float(lines[3].split()[3]), (9.7018 - 9.913857) / 9.913857, rtol=1e-2)
