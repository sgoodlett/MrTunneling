import warnings
import numpy as np
import pytest
import qcelemental as qcel

import mrtunneling
from mrtunneling.constants import hbar, kb
from mrtunneling.bead import Bead
from mrtunneling.instanton import Instanton
from mrtunneling.utils import proc_Hess, update_molecule
from .models import (build_model_ring, model_bead_geometries, CH5VBMMDriver,
                     MODEL_GEOM, MODEL_SYMBOLS)


# ---------------------------------------------------------------- basics

def test_crossover_temperature(model_inst):
    assert np.isclose(model_inst.crossover_T(), hbar * abs(model_inst.wb) / (2 * np.pi * kb))

def test_ch5_crossover_temperature(ch5):
    inst, ts = ch5
    # VBMM surface: imaginary frequency 1488 cm-1, T_c = 340.7 K
    assert np.isclose(inst.wb * qcel.constants.conversion_factor("hartree", "wavenumber"),
                      -1488.05, atol=0.1)
    assert np.isclose(inst.crossover_T(), 340.75, atol=0.05)


# ------------------------------------------------------------ opt plan

def test_read_opt_plan_defaults_and_overrides(model_inst, capsys):
    model_inst.read_opt_plan({"max_iter": 7, "opt_method": "evf"})
    assert model_inst.max_iter == 7 and model_inst.opt_method == "evf"
    for key, value in Instanton._default_opt_plan.items():
        if key not in ("max_iter", "opt_method"):
            assert getattr(model_inst, key) == value
    assert model_inst.do_exact_hess_updates is True       # default hess_every = 10
    assert capsys.readouterr().out == ""                  # print_out defaults to False

def test_read_opt_plan_prints_every_setting(model_inst, capsys):
    model_inst.read_opt_plan({"hess_every": 0}, print_out=True)
    out = capsys.readouterr().out
    assert "6 half-ring beads (N = 12), T = 300.0 K" in out
    for key in Instanton._default_opt_plan:
        assert key in out
    assert model_inst.do_exact_hess_updates is False

@pytest.mark.parametrize("plan", [{"not_an_option": 1}, {"save_every": 0},
                                  {"save_every": 2.5}, {"save_every": -1}])
def test_read_opt_plan_rejects_bad_input(model_inst, plan):
    with pytest.raises(ValueError):
        model_inst.read_opt_plan(plan)


# ------------------------------------------------------ convergence check

def test_check_convergence_passes_when_all_criteria_met(model_inst):
    model_inst.read_opt_plan({})
    n = len(model_inst.beads) * len(model_inst.beads[0])
    natoms_total = len(model_inst.beads) * model_inst.beads[0].natoms
    tiny = np.full(n, 1e-5)
    assert model_inst.check_convergence(tiny, tiny) is True
    info = model_inst.convergence_info
    # RMS is per atom: |v| / sqrt(number of atoms in the half ring polymer)
    assert np.isclose(info["rms_step"], np.linalg.norm(tiny) / np.sqrt(natoms_total))
    assert np.isclose(info["max_grad"], 1e-5)
    assert all(info[k + "_ok"] for k in Instanton._conv_keys)

@pytest.mark.parametrize("failing", Instanton._conv_keys)
def test_check_convergence_each_criterion(model_inst, failing):
    # Thresholds (defaults): steps 1e-2 (RMS and max), gradients 1e-3 (RMS and max).
    # Each case violates exactly one criterion, with the other three met.
    model_inst.read_opt_plan({})
    n = len(model_inst.beads) * len(model_inst.beads[0])
    step = np.zeros(n)
    grad = np.zeros(n)
    kind, which = failing.split("_")[1], failing.split("_")[0]
    target = model_inst.step_rms_convergence if kind == "step" else model_inst.grad_rms_convergence
    v = step if kind == "step" else grad
    if which == "rms":
        v[:] = 0.8 * target          # RMS per atom = 0.8 sqrt(3) target > target, max < target
    else:
        v[0] = 2.0 * target          # max > target, RMS per atom = 2 target / sqrt(24) < target
    assert model_inst.check_convergence(step, grad) is False
    info = model_inst.convergence_info
    assert {k for k in Instanton._conv_keys if not info[k + "_ok"]} == {failing}


# -------------------------------------------------------------- EF steps

def test_ef_step_matches_dense_implementation(model_inst):
    model_inst.old_Hevals = model_inst.old_Hevecs = None
    ok, h = model_inst.take_step_EF()
    info_banded = dict(model_inst.step_info)
    model_inst.old_Hevals = model_inst.old_Hevecs = None
    with pytest.warns(FutureWarning, match="take_step_EF"):
        ok_dense, h_dense = model_inst.take_step_EF_dense()
    assert ok and ok_dense
    assert np.allclose(h, h_dense, rtol=1e-8, atol=1e-12 * np.abs(h_dense).max())
    ev = np.linalg.eigvalsh(model_inst.hessian())
    assert np.isclose(info_banded["h_1"], ev[0]) and np.isclose(info_banded["h_2"], ev[1])
    assert info_banded == pytest.approx(model_inst.step_info)

def test_ef_step_tracks_lowest_eigenvector(model_inst, capsys):
    model_inst.old_Hevals = model_inst.old_Hevecs = None
    model_inst.take_step_EF()
    v0 = model_inst.old_Hevecs[:, 0]
    H = model_inst.hessian()
    assert np.isclose(abs(v0 @ np.linalg.eigh(H)[1][:, 0]), 1.0, atol=1e-8)
    model_inst.take_step_EF()                      # same Hessian: overlap 1, no message
    assert "!" not in capsys.readouterr().out
    other = np.linalg.eigh(H)[1][:, 5]             # pretend the previous mode was different
    model_inst.old_Hevecs = other[:, None]
    model_inst.take_step_EF()
    assert "Lowest Hessian eigenvector changed" in capsys.readouterr().out

def test_ef_step_vanishes_at_converged_instanton(ch5):
    inst, _ = ch5
    inst.old_Hevals = inst.old_Hevecs = None
    ok, h = inst.take_step_EF()
    assert ok
    assert np.abs(h).max() < 1e-6
    # Converged to max gradient < 1e-8, but the fixture only has XYZ files,
    # which read_state reads with geometries rounded to 1e-8 bohr (see
    # test_read_state_keeps_full_geometry_precision), and the stiff inter-bead
    # springs turn that into a ~4e-7 gradient
    assert np.abs(inst.gradient()).max() < 1e-6
    # Half ring polymer Hessian at the instanton: exactly one negative mode
    ev = np.linalg.eigvalsh(inst.hessian())
    assert ev[0] < -1e-3 and abs(ev[1]) < 1e-3 * abs(ev[0])


# ---------------------------------------------------- initiation from TS

def test_initiate_from_ts_builds_path_along_imaginary_mode(ch5):
    _, ts = ch5
    n, delta = 9, 0.1
    inst = Instanton.initiate_from_TS(250.0, ts.mol, ts.hessian, n, None, delta=delta)
    freqs, modes = proc_Hess(ts.mol, ts.hessian)
    assert len(inst.beads) == n and inst.N == 2 * n
    assert inst.wb == freqs[0] and inst.T == 250.0
    dist = lambda g: np.linalg.norm(g[:, None] - g[None], axis=-1)
    for i, bead in enumerate(inst.beads):
        # Alignment is a rigid motion, so compare interatomic distances
        expected = ts.mol.geometry + delta * np.cos(np.pi * i / (n - 1)) * modes[:, 0].reshape(-1, 3)
        assert np.allclose(dist(bead.mol.geometry), dist(expected), atol=1e-10)
        assert not bead.has_data

def test_initiate_from_ts_requires_imaginary_mode(ch5):
    _, ts = ch5
    with pytest.raises(ValueError, match="positive frequency"):
        Instanton.initiate_from_TS(250.0, ts.mol, np.eye(len(ts)), 4, None)


# ----------------------------------------------------- save / read state

def _legacy_save_state(inst, d):
    # The original save_state, through qcelemental's xyz writer and np.savetxt
    d.mkdir(parents=True, exist_ok=True)
    def s(b):
        lines = b.mol.to_string("xyz").splitlines()
        lines[1] = f"   {b.energy:14.10f}" if b.has_V else f"   {0.0}"
        return "\n".join(lines)
    (d / "all_structs.xyz").write_text("\n>\n".join(s(b) for b in inst.beads))
    for i, b in enumerate(inst.beads):
        (d / f"bead_{i}.mol").write_text(s(b))
        if b.has_grad:
            np.savetxt(d / f"bead_{i}.grad", b._grad)
        if b.has_hess:
            np.savetxt(d / f"bead_{i}.hess", b._hess)
    (d / "other_data.dat").write_text(f"wb:{inst.wb}\nT:{inst.T}")

def test_save_state_files_identical_to_legacy_format(model_inst, tmp_path):
    # The legacy files are unchanged; bead_i.json (the full molecule) is new
    model_inst.save_state(tmp_path / "new")
    _legacy_save_state(model_inst, tmp_path / "old")
    names = sorted(p.name for p in (tmp_path / "old").iterdir())
    json_names = [f"bead_{i}.json" for i in range(len(model_inst.beads))]
    assert sorted(names + json_names) == sorted(p.name for p in (tmp_path / "new").iterdir())
    for name in names:
        assert (tmp_path / "new" / name).read_bytes() == (tmp_path / "old" / name).read_bytes(), name

def _unrounded_inst():
    # Geometries as an optimization produces them: set through the Bead.mol
    # setter (Molecule.copy), so not rounded to qcelemental's 1e-8 bohr
    inst = build_model_ring(Instanton, der_lvl=None)
    rng = np.random.default_rng(7)
    for b in inst.beads:
        b.mol = b.mol.geometry + 1e-9 * np.pi * rng.standard_normal(b.mol.geometry.shape)
    inst.evaluate_all_beads(der_lvl=2)
    return inst

def test_save_and_read_state_round_trip(tmp_path):
    inst = _unrounded_inst()
    inst.save_state(str(tmp_path / "state"))
    back = Instanton.read_state(tmp_path / "state")
    assert back.wb == inst.wb and back.T == inst.T and back.N == inst.N
    for a, b in zip(inst.beads, back.beads):
        assert np.allclose(a.mol.geometry, b.mol.geometry, atol=1e-8)
        assert np.isclose(a.energy, b.energy, atol=1e-10)
        assert np.array_equal(a.gradient, b.gradient)
        assert np.array_equal(a.hessian, b.hessian)

def test_read_state_keeps_full_geometry_precision(tmp_path):
    # The XYZ alone gives geometries rounded to 1e-8 bohr, which the inter-bead
    #   springs (k ~ m N^2 / beta^2) amplify into gradient errors on restart;
    #   bead_i.json keeps them exactly
    inst = _unrounded_inst()
    inst.save_state(tmp_path / "state")
    back = Instanton.read_state(tmp_path / "state")
    for a, b in zip(inst.beads, back.beads):
        assert np.array_equal(a.mol.geometry, b.mol.geometry)

def _labelled_inst():
    # Beads whose molecule has what XYZ cannot hold: a deuterium, a charge,
    #   and a non-default multiplicity
    mol = qcel.models.Molecule(symbols=MODEL_SYMBOLS, geometry=MODEL_GEOM,
                               masses=[12.0, 2.014101778, 15.99491462, 14.003074],
                               molecular_charge=1, molecular_multiplicity=4)
    rng = np.random.default_rng(3)
    beads = [Bead(update_molecule(mol, geometry=MODEL_GEOM + 0.05 * rng.standard_normal(MODEL_GEOM.shape)))
             for _ in range(3)]
    return Instanton(-0.005, 300.0, beads, None), mol

def test_read_state_keeps_isotopes_charge_and_multiplicity(tmp_path):
    inst, mol = _labelled_inst()
    inst.save_state(tmp_path / "state")
    with warnings.catch_warnings():
        warnings.simplefilter("error") # No XYZ fallback warning
        back = Instanton.read_state(tmp_path / "state")
    for a, b in zip(inst.beads, back.beads):
        assert np.array_equal(b.mol.masses, mol.masses) and np.array_equal(b.masses, a.masses)
        assert b.mol.molecular_charge == 1 and b.mol.molecular_multiplicity == 4
        assert b.mol.fix_com and b.mol.fix_orientation
        assert np.array_equal(a.mol.geometry, b.mol.geometry)

def test_read_state_without_json_falls_back_to_xyz_with_warning(tmp_path):
    # Restart directories saved before bead_i.json existed
    inst, mol = _labelled_inst()
    inst.save_state(tmp_path / "state")
    for p in (tmp_path / "state").glob("*.json"):
        p.unlink()
    with pytest.warns(UserWarning, match="no bead_<i>.json for 3 of 3 beads"):
        back = Instanton.read_state(tmp_path / "state")
    for a, b in zip(inst.beads, back.beads):
        assert np.allclose(a.mol.geometry, b.mol.geometry, rtol=0, atol=1e-8)
        assert b.mol.masses[1] == pytest.approx(1.00782503, abs=1e-6) # Plain H: the XYZ has no isotope

def test_save_and_read_state_keeps_qcelemental_v2_molecules(tmp_path):
    v2 = pytest.importorskip("qcelemental.models.v2")
    beads = [Bead(v2.Molecule(symbols=MODEL_SYMBOLS, geometry=g, molecular_charge=1,
                              molecular_multiplicity=4))
             for g in model_bead_geometries(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("error") # No pydantic deprecation warnings
        beads[0].mol = beads[0].mol.geometry + 1e-9 * np.pi
        Instanton(-0.005, 300.0, beads, None).save_state(tmp_path / "state")
        back = Instanton.read_state(tmp_path / "state")
    for a, b in zip(beads, back.beads):
        assert type(b.mol) is v2.Molecule
        assert b.mol.molecular_multiplicity == 4
        assert np.array_equal(a.mol.geometry, b.mol.geometry)

def test_restart_sets_driver_and_temperature(model_inst, tmp_path, model_driver):
    model_inst.save_state(tmp_path / "state")
    r = Instanton.restart(tmp_path / "state", model_driver, temp=275.0, restart_at=12)
    assert r.task_driver is model_driver and r.T == 275.0 and r.restart_at == 12


# ------------------------------------------------ optimization (chempotpy)

def test_optimize_from_converged_instanton(ch5, tmp_path, capsys):
    pytest.importorskip("chempotpy")
    inst, _ = ch5
    inst.task_driver = CH5VBMMDriver()
    plan = {"opt_method": "evf", "hess_every": 0, "max_iter": 10, "save_every": 3,
            "grad_rms_convergence": 1e-6, "grad_max_convergence": 1e-6,
            "step_rms_convergence": 1e-6, "step_max_convergence": 1e-6}
    geom0 = [b.mol.geometry.copy() for b in inst.beads]
    assert inst.optimize(plan, save_dir_prefix=str(tmp_path) + "/") == 0
    out = capsys.readouterr().out
    assert "Converged after 1 steps" in out
    # step_0 is always written, then every save_every steps and the converged step
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step_0", "step_1"]
    for g0, b in zip(geom0, inst.beads):
        assert np.allclose(g0, b.mol.geometry, atol=1e-5)
