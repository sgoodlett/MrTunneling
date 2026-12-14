import pytest
import numpy as np
import qcelemental as qcel
from mrtunneling.task_driver import TaskDriver
from mrtunneling.bead import Bead, _write_array_txt
from mrtunneling.constants import au_to_amu
from .models import MorsePairDriver, model_molecule, MODEL_GEOM

class FauxTaskDriver(TaskDriver):
    def energy(self, mol):
        return 0.0
    def gradient(self, mol):
        return np.zeros(mol.geometry.shape)
    def hessian(self, mol):
        return np.zeros((len(mol.geometry.flatten()), len(mol.geometry.flatten())))

ftd = FauxTaskDriver()

mol = qcel.models.Molecule.from_data({
    "symbols": ["H","H"],
    "geometry": np.array([[0.4,0.0,0.0],[-0.4,0.0,0.0]])
})

def test_bead_energy():
    b = Bead(mol)
    assert b.has_V is False
    assert b.has_data is False
    with pytest.raises(AttributeError):
        b.energy
    b.energy = ftd.energy
    assert b.has_V is True
    assert b.has_data is True
    assert b.energy == 0.0

def test_bead_gradient():
    b = Bead(mol)
    assert b.has_grad is False
    assert b.has_data is False
    with pytest.raises(AttributeError):
        b.gradient
    b.gradient = ftd.gradient
    assert b.has_grad is True
    assert b.has_data is True
    assert np.isclose(b.gradient, np.zeros(len(b))).all()

def test_bead_hessian():
    b = Bead(mol)
    assert b.has_hess is False
    assert b.has_data is False
    with pytest.raises(AttributeError):
        b.hessian
    b.hessian = ftd.hessian
    assert b.has_hess is True
    assert b.has_data is True
    assert np.isclose(b.hessian, np.zeros((len(b), len(b)))).all()


# ----------------------------------------------------------------- attributes

def test_bead_masses_and_mass_weighting():
    b = Bead(model_molecule())
    m_amu = np.asarray(b.mol.masses)
    assert b.natoms == 4 and len(b) == 12
    assert np.allclose(b.masses, np.repeat(m_amu, 3) / au_to_amu)  # electron masses
    assert np.allclose(np.diag(b.M)**2, b.masses)
    assert np.allclose(b.M @ b.Minv, np.eye(12))
    assert np.array_equal(b.x, np.asarray(b.mol.geometry).flatten())

def test_gradient_is_flattened_and_size_checked(model_driver):
    b = Bead(model_molecule())
    b.gradient = model_driver.gradient          # driver returns (natoms, 3)
    assert b.gradient.shape == (12,)
    with pytest.raises(ValueError):
        b.gradient = lambda m: np.zeros(5)

def test_hessian_shape_checked():
    b = Bead(model_molecule())
    with pytest.raises(ValueError):
        b.hessian = lambda m: np.zeros((12, 11))

def test_set_values_match_assigning_functions(model_driver):
    mol = model_molecule()
    a, b = Bead(mol), Bead(mol)
    a.energy, a.gradient, a.hessian = model_driver.energy, model_driver.gradient, model_driver.hessian
    b.set_energy(model_driver.energy(mol))
    b.set_gradient(model_driver.gradient(mol))
    b.set_hessian(model_driver.hessian(mol))
    assert b.has_V and b.has_grad and b.has_hess
    assert b.energy == a.energy
    assert np.array_equal(b.gradient, a.gradient) and b.gradient.shape == (12,)
    assert np.array_equal(b.hessian, a.hessian)

@pytest.mark.parametrize("setter, bad", [("set_gradient", np.zeros(5)),
                                         ("set_hessian", np.zeros((12, 11))),
                                         ("set_hessian", np.zeros(144))])
def test_set_values_check_shapes(setter, bad):
    b = Bead(model_molecule())
    with pytest.raises(ValueError):
        getattr(b, setter)(bad)
    assert not b.has_data

def test_setting_geometry_clears_data(model_driver):
    b = Bead(model_molecule())
    b.energy, b.gradient, b.hessian = model_driver.energy, model_driver.gradient, model_driver.hessian
    b.mol = MODEL_GEOM + 0.01
    assert not (b.has_V or b.has_grad or b.has_hess or b.has_data)
    assert np.allclose(b.mol.geometry, MODEL_GEOM + 0.01)


# ------------------------------------------------------- update and Bofill

def test_update_requires_full_data(model_driver):
    b = Bead(model_molecule())
    b.energy, b.gradient = model_driver.energy, model_driver.gradient
    with pytest.raises(AttributeError):
        b.update(MODEL_GEOM + 0.01)

def test_update_keeps_previous_point(model_driver):
    b = Bead(model_molecule())
    b.energy, b.gradient, b.hessian = model_driver.energy, model_driver.gradient, model_driver.hessian
    E0, g0, H0 = b.energy, b.gradient.copy(), b.hessian.copy()
    b.update(MODEL_GEOM + 0.01)
    assert np.allclose(b._oldmol.geometry, MODEL_GEOM)
    assert b._oldV == E0 and np.array_equal(b._oldgrad, g0) and np.array_equal(b._oldhess, H0)
    assert np.allclose(b.mol.geometry, MODEL_GEOM + 0.01)
    assert not b.has_data

@pytest.mark.xfail(strict=True, reason=(
    "Bead.update_hessian adds the Powell (PSB) term's (dq.Z/dq.dq^2) dq dq^T piece "
    "instead of subtracting it, so the update does not satisfy the secant condition. "
    "Remove this marker once the sign is fixed."))
def test_bofill_update_satisfies_secant_condition(model_driver):
    # Any Bofill (MS/PSB mix) update must satisfy H_new dq = dg and stay symmetric
    rng = np.random.default_rng(3)
    b = Bead(model_molecule())
    b.energy, b.gradient, b.hessian = model_driver.energy, model_driver.gradient, model_driver.hessian
    step = 0.02 * rng.standard_normal(MODEL_GEOM.shape)
    b.update(MODEL_GEOM + step)
    b.energy, b.gradient = model_driver.energy, model_driver.gradient
    H_new = b.update_hessian(b.mol)
    dq = step.flatten()
    dg = b.gradient - b._oldgrad
    assert np.allclose(H_new @ dq, dg, rtol=1e-8, atol=1e-12)
    assert np.allclose(H_new, H_new.T)
    # Closer to the true Hessian at the new point than the old Hessian was
    H_true = model_driver.hessian(b.mol)
    assert np.linalg.norm(H_new - H_true) < np.linalg.norm(b._oldhess - H_true)

def test_bofill_update_needs_previous_hessian():
    b = Bead(model_molecule())
    with pytest.raises(AttributeError):
        b.update_hessian(b.mol)


# ------------------------------------------------------------- text output

def _legacy_str(bead):
    # The original Bead.__str__, through qcelemental's xyz writer
    lines = bead.mol.to_string("xyz").splitlines()
    lines[1] = f"   {bead.energy:14.10f}" if bead.has_V else f"   {0.0}"
    return "\n".join(lines)

@pytest.mark.parametrize("with_energy", [True, False])
def test_str_matches_qcelemental_xyz(model_driver, with_energy):
    b = Bead(model_molecule())
    if with_energy:
        b.energy = model_driver.energy
    assert str(b) == _legacy_str(b)
    lines = str(b).splitlines()
    assert lines[0] == "4" and len(lines) == 6
    assert lines[1] == (f"   {b.energy:14.10f}" if with_energy else "   0.0")

def test_str_round_trips_through_qcelemental(tmp_path, model_driver):
    # read_state reads bead_i.mol files with Molecule.from_file
    b = Bead(model_molecule())
    b.energy = model_driver.energy
    (tmp_path / "bead_0.mol").write_text(str(b))
    back = qcel.models.Molecule.from_file(tmp_path / "bead_0.mol")
    assert list(back.symbols) == list(b.mol.symbols)
    assert np.allclose(back.geometry, b.mol.geometry, atol=1e-11)

@pytest.mark.parametrize("shape", [(7,), (5, 5), (12, 12), (1, 4)])
def test_write_array_txt_matches_savetxt(tmp_path, shape):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape) * 10.0**rng.integers(-12, 4, size=shape)
    _write_array_txt(tmp_path / "fast.txt", a)
    np.savetxt(tmp_path / "ref.txt", a)
    assert (tmp_path / "fast.txt").read_bytes() == (tmp_path / "ref.txt").read_bytes()
    assert np.array_equal(np.loadtxt(tmp_path / "fast.txt").reshape(shape), a)

def test_write_creates_expected_files(tmp_path, model_driver):
    b = Bead(model_molecule())
    b.energy = model_driver.energy
    b.write(tmp_path, 3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bead_3.mol"]
    b.gradient, b.hessian = model_driver.gradient, model_driver.hessian
    b.write(tmp_path, 4)
    assert {p.name for p in tmp_path.iterdir()} >= {"bead_4.mol", "bead_4.grad", "bead_4.hess"}
    assert (tmp_path / "bead_4.mol").read_text() == str(b)
    assert np.array_equal(np.loadtxt(tmp_path / "bead_4.hess"), b.hessian)
