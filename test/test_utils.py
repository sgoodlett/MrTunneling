import io
import warnings
import numpy as np
import pytest
import qcelemental as qcel

from mrtunneling.constants import au_to_amu
from mrtunneling.utils import proc_Hess, deprecated, ProgressBar
from .models import MorsePairDriver


# ---------------------------------------------------------------- proc_Hess

def test_proc_hess_diatomic_harmonic_frequency():
    # Diatomic at the Morse minimum: one vibration with omega = sqrt(k / mu),
    # k = 2 a^2 D, and five zero (translation/rotation) modes.
    driver = MorsePairDriver(2)
    r0 = driver.r0[0]
    mol = qcel.models.Molecule(symbols=["H", "Cl"], geometry=[[0, 0, 0], [0.3, 0.4, r0 * 0.9]],
                               fix_com=True, fix_orientation=True)
    # Put the atoms exactly r0 apart along an arbitrary direction
    u = np.array([0.3, 0.4, 0.9]); u /= np.linalg.norm(u)
    mol = mol.copy(update={"geometry": np.array([np.zeros(3), r0 * u])})
    freqs, modes = proc_Hess(mol, driver.hessian(mol))

    k = 2 * driver.a[0]**2 * driver.D[0]
    m1, m2 = np.asarray(mol.masses) / au_to_amu  # m_e
    omega = np.sqrt(k * (m1 + m2) / (m1 * m2))
    assert np.isclose(freqs[-1], omega, rtol=1e-9)
    assert np.allclose(freqs[:-1], 0.0, atol=1e-7)
    # The vibrational mode (in Cartesian displacements) is along the bond
    v = modes[:, -1].reshape(2, 3)
    assert np.isclose(abs(np.dot(v[0] - v[1], u)) / np.linalg.norm(v[0] - v[1]), 1.0)

def test_proc_hess_imaginary_mode_is_negative():
    mol = qcel.models.Molecule(symbols=["H", "H"], geometry=[[0, 0, 0], [0, 0, 1.4]],
                               fix_com=True, fix_orientation=True)
    H = np.zeros((6, 6))
    H[2, 2] = H[5, 5] = -0.1
    H[2, 5] = H[5, 2] = 0.1
    freqs, _ = proc_Hess(mol, H)
    assert freqs[0] < 0
    assert np.allclose(freqs[1:], 0.0, atol=1e-7)


# --------------------------------------------------------------- deprecated

def test_deprecated_warns_and_passes_through():
    @deprecated("new_function")
    def old_function(x, y=1):
        """Original docstring."""
        return x + y

    with pytest.warns(FutureWarning, match="old_function is deprecated.*new_function"):
        assert old_function(2, y=3) == 5
    assert old_function.__name__ == "old_function"
    assert old_function.__doc__.startswith("DEPRECATED: use new_function")
    assert "Original docstring." in old_function.__doc__

def test_deprecated_warning_points_at_caller():
    @deprecated("x")
    def f():
        return None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f()
    assert w[0].filename == __file__


# -------------------------------------------------------------- ProgressBar

class FakeTTY(io.StringIO):
    def isatty(self):
        return True

def _frames(text):
    return [f for f in text.split("\r") if f.strip()]

@pytest.mark.parametrize("total", [1, 7, 20, 137, 1000])
def test_progress_bar_terminal_increments_and_fixed_width(total):
    out = FakeTTY()
    bar = ProgressBar(total, "Evaluating", stream=out)
    for i in range(total):
        bar.update(i + 1)
    bar.close()
    frames = [f.rstrip("\n") for f in _frames(out.getvalue())]
    pcts = [int(f.rsplit(maxsplit=1)[-1].rstrip("%")) for f in frames]
    # Only whole multiples of 5 %, never repeated while running, ending at 100 %
    assert all(p % 5 == 0 for p in pcts)
    assert pcts[:-1] == sorted(set(pcts[:-1]))
    assert pcts[-1] == 100 and out.getvalue().endswith("\n")
    assert len(frames) <= 22
    # Bar is always 20 characters, whatever the total
    assert {len(f.split("[")[1].split("]")[0]) for f in frames} == {20}
    assert len({len(f) for f in frames}) == 1

def test_progress_bar_terminal_transient_erases_itself():
    out = FakeTTY()
    bar = ProgressBar(10, "Evaluating", stream=out, transient=True)
    for i in range(10):
        bar.update(i + 1)
    bar.close()
    assert out.getvalue().endswith("\r")
    assert out.getvalue().rsplit("\r", 2)[-2].strip() == ""
    assert "\n" not in out.getvalue()

def test_progress_bar_file_writes_one_finished_line():
    out = io.StringIO()  # not a terminal
    bar = ProgressBar(50, "Evaluating 50 beads", stream=out)
    for i in range(50):
        bar.update(i + 1)
    bar.close()
    assert "\r" not in out.getvalue()
    lines = out.getvalue().splitlines()
    assert len(lines) == 1
    assert lines[0].strip().startswith("Evaluating 50 beads")
    assert lines[0].endswith("[" + "#" * 20 + "] 100%")

def test_progress_bar_file_transient_writes_nothing():
    out = io.StringIO()
    bar = ProgressBar(50, "Evaluating", stream=out, transient=True)
    for i in range(50):
        bar.update(i + 1)
    bar.close()
    assert out.getvalue() == ""
