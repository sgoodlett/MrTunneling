"""
TaskDriver.compute / map_compute and ParslTaskDriver.

Tests that need Parsl are skipped when it isn't installed. The thread-pool
tests run in the default suite; the HighThroughputExecutor test starts worker
processes, which takes several seconds, so it is marked slow (--runslow).
"""
import os
import sys
import pathlib
import numpy as np
import pytest
from mrtunneling import ParslTaskDriver, TaskDriver
from mrtunneling.instanton import Instanton
from .models import (MorsePairDriver, SetupEnvMorseDriver, build_model_ring,
                     model_molecule, MODEL_SYMBOLS)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATOMS = len(MODEL_SYMBOLS)


def _bead_data(rp):
    out = []
    for b in rp.beads:
        out.append((b.energy if b.has_V else None,
                    b.gradient.copy() if b.has_grad else None,
                    b.hessian.copy() if b.has_hess else None,
                    b.exact_hessian))
    return out

def _assert_same_beads(a, b):
    assert len(a) == len(b)
    for (Va, ga, Ha, xa), (Vb, gb, Hb, xb) in zip(a, b):
        assert Va == Vb and xa == xb
        for qa, qb in ((ga, gb), (Ha, Hb)):
            assert (qa is None) == (qb is None)
            if qa is not None:
                assert np.array_equal(qa, qb)


# --------------------------------------------------- serial TaskDriver hooks

@pytest.mark.parametrize("request_", [dict(energy=True), dict(energy=False, gradient=True),
                                      dict(energy=False, hessian=True),
                                      dict(energy=True, gradient=True, hessian=True)])
def test_compute_returns_only_requested_quantities(request_):
    d = MorsePairDriver(NATOMS)
    mol = model_molecule()
    out = d.compute(mol, **request_)
    want = {k for k in ("energy", "gradient", "hessian") if request_.get(k, k == "energy")}
    assert set(out) == want
    if "energy" in out:
        assert out["energy"] == d.energy(mol)
    if "gradient" in out:
        assert np.array_equal(out["gradient"], d.gradient(mol))
    if "hessian" in out:
        assert np.array_equal(out["hessian"], d.hessian(mol))

def test_map_compute_keeps_order_and_reports_progress():
    d = MorsePairDriver(NATOMS)
    rp = build_model_ring(n=4, der_lvl=None)
    jobs = [(b.mol, {"energy": True}) for b in rp.beads]
    seen = []
    results = d.map_compute(jobs, callback=seen.append)
    assert seen == [1, 2, 3, 4]
    assert [r["energy"] for r in results] == [d.energy(b.mol) for b in rp.beads]


class _RecordingDriver(MorsePairDriver):
    def __init__(self, natoms):
        super().__init__(natoms)
        self.calls = []
    def map_compute(self, jobs, callback=None):
        self.calls.append([dict(r) for _, r in jobs])
        return super().map_compute(jobs, callback)

def test_evaluate_all_beads_sends_beads_in_one_batch():
    rp = build_model_ring(n=5, der_lvl=None)
    d = rp.task_driver = _RecordingDriver(NATOMS)
    rp.evaluate_all_beads(der_lvl=2)
    all_three = {"energy": True, "gradient": True, "hessian": True}
    assert d.calls == [[all_three] * 5]
    rp.evaluate_all_beads(der_lvl=2)            # everything known: no calls
    assert len(d.calls) == 1
    for b in rp.beads:
        b.update(b.mol.geometry + 0.01)
    rp.evaluate_all_beads(der_lvl=1, update_hess=True)
    assert d.calls[-1] == [{"energy": True, "gradient": True, "hessian": False}] * 5

def test_evaluate_all_beads_only_sends_beads_that_need_work():
    rp = build_model_ring(n=4, der_lvl=1)
    d = rp.task_driver = _RecordingDriver(NATOMS)
    rp.beads[2].mol = rp.beads[2].mol.geometry + 0.01      # clears bead 2 only
    rp.evaluate_all_beads(der_lvl=1)
    assert d.calls == [[{"energy": True, "gradient": True, "hessian": False}]]

def test_evaluate_all_beads_checks_result_count():
    class Short(MorsePairDriver):
        def map_compute(self, jobs, callback=None):
            return super().map_compute(jobs, callback)[:-1]
    rp = build_model_ring(n=3, der_lvl=None)
    rp.task_driver = Short(NATOMS)
    with pytest.raises(RuntimeError, match="2 results for 3 beads"):
        rp.evaluate_all_beads(der_lvl=0)


# ------------------------------------------------------ ParslTaskDriver setup

def test_parsl_driver_rejects_bad_drivers():
    with pytest.raises(TypeError):
        ParslTaskDriver(object())
    with pytest.raises(TypeError):
        ParslTaskDriver(ParslTaskDriver(MorsePairDriver(NATOMS)))

def test_parsl_driver_is_a_task_driver():
    assert isinstance(ParslTaskDriver(MorsePairDriver(NATOMS)), TaskDriver)

def test_parsl_driver_explains_missing_parsl(monkeypatch):
    monkeypatch.setitem(sys.modules, "parsl", None)       # import parsl fails
    pd = ParslTaskDriver(MorsePairDriver(NATOMS))
    with pytest.raises(ImportError, match="pip install parsl"):
        pd.energy(model_molecule())


# ----------------------------------------------- ParslTaskDriver with Parsl

@pytest.fixture
def parsl_threads(tmp_path):
    parsl = pytest.importorskip("parsl")
    from parsl.config import Config
    from parsl.executors import ThreadPoolExecutor
    config = Config(executors=[ThreadPoolExecutor(max_threads=4, label="threads")],
                    run_dir=str(tmp_path / "runinfo"))
    with parsl.load(config) as dfk:
        yield dfk

@pytest.mark.parametrize("der_lvl", [0, 1, 2])
def test_parsl_evaluate_all_beads_matches_serial(parsl_threads, der_lvl):
    serial = build_model_ring(n=6, der_lvl=der_lvl)
    parallel = build_model_ring(n=6, der_lvl=None)
    parallel.task_driver = ParslTaskDriver(MorsePairDriver(NATOMS))
    parallel.evaluate_all_beads(der_lvl=der_lvl)
    _assert_same_beads(_bead_data(serial), _bead_data(parallel))

def test_parsl_hessian_update_matches_serial(parsl_threads):
    rings = [build_model_ring(n=4, der_lvl=2) for _ in range(2)]
    rings[1].task_driver = ParslTaskDriver(MorsePairDriver(NATOMS))
    for rp in rings:
        for b in rp.beads:
            b.update(b.mol.geometry + 0.01)
        rp.evaluate_all_beads(der_lvl=1, update_hess=True)
    _assert_same_beads(_bead_data(rings[0]), _bead_data(rings[1]))

def test_parsl_single_calls_match_driver(parsl_threads):
    d = MorsePairDriver(NATOMS)
    pd = ParslTaskDriver(d)
    mol = model_molecule()
    assert pd.energy(mol) == d.energy(mol)
    assert np.array_equal(pd.gradient(mol), d.gradient(mol))
    assert np.array_equal(pd.hessian(mol), d.hessian(mol))
    assert set(pd.compute(mol, energy=True, gradient=True)) == {"energy", "gradient"}

def test_parsl_progress_callback_counts_every_task(parsl_threads):
    rp = build_model_ring(n=5, der_lvl=None)
    seen = []
    pd = ParslTaskDriver(MorsePairDriver(NATOMS))
    pd.map_compute([(b.mol, {"energy": True}) for b in rp.beads], callback=seen.append)
    assert seen == [1, 2, 3, 4, 5]

def test_parsl_calls_setup_env(parsl_threads):
    rp = build_model_ring(n=3, der_lvl=None)
    d = SetupEnvMorseDriver(NATOMS)
    with pytest.raises(RuntimeError, match="setup_env"):
        d.energy(rp.beads[0].mol)                   # not set up on this side
    rp.task_driver = ParslTaskDriver(d)
    rp.evaluate_all_beads(der_lvl=2)
    assert all(b.has_V and b.has_grad and b.has_hess for b in rp.beads)

def test_parsl_failure_waits_for_all_and_reports(parsl_threads):
    class FailsOnBead(MorsePairDriver):
        def __init__(self, natoms, bad_geom):
            super().__init__(natoms)
            self.bad_geom = bad_geom
        def hessian(self, mol):
            if np.array_equal(mol.geometry, self.bad_geom):
                raise ValueError("SCF did not converge")
            return super().hessian(mol)
    rp = build_model_ring(n=4, der_lvl=None)
    rp.task_driver = ParslTaskDriver(FailsOnBead(NATOMS, rp.beads[2].mol.geometry))
    with pytest.raises(RuntimeError, match=r"1 of 4 Parsl tasks failed. First failure, job 2") as e:
        rp.evaluate_all_beads(der_lvl=2)
    assert isinstance(e.value.__cause__, ValueError)
    assert not any(b.has_data for b in rp.beads)    # nothing half-stored

def test_parsl_instanton_optimization_matches_serial(parsl_threads, tmp_path):
    plan = {"opt_method": "evf", "hess_every": 0, "max_iter": 4, "save_every": 100,
            "grad_rms_convergence": 1e-12, "grad_max_convergence": 1e-12,
            "step_rms_convergence": 1e-12, "step_max_convergence": 1e-12}
    insts = [build_model_ring(Instanton, n=6, der_lvl=None) for _ in range(2)]
    insts[1].task_driver = ParslTaskDriver(MorsePairDriver(NATOMS))
    for k, inst in enumerate(insts):
        with pytest.raises(Exception, match="Max number of iterations"):
            inst.optimize(plan, save_dir_prefix=str(tmp_path / f"run{k}") + "/",
                          print_opt_plan=False)
    for a, b in zip(*(inst.beads for inst in insts)):
        assert np.array_equal(a.mol.geometry, b.mol.geometry)
    _assert_same_beads(_bead_data(insts[0]), _bead_data(insts[1]))


@pytest.mark.slow
def test_parsl_htex_workers(tmp_path, monkeypatch):
    """
        Real worker processes: the driver is pickled, setup_env runs on the
        worker, and no calculation happens in this process.
    """
    parsl = pytest.importorskip("parsl")
    from parsl.config import Config
    from parsl.executors import HighThroughputExecutor
    from parsl.providers import LocalProvider
    # The interchange and the workers are started as commands, and inherit
    #   this environment: put this interpreter's scripts on PATH (in case the
    #   environment isn't activated) and make the repository importable
    #   (mrtunneling and test.models)
    monkeypatch.setenv("PATH", os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        p for p in (str(REPO_ROOT), os.environ.get("PYTHONPATH")) if p))
    config = Config(
        executors=[HighThroughputExecutor(
            label="htex", max_workers_per_node=2, cores_per_worker=1,
            provider=LocalProvider(init_blocks=1, max_blocks=1))],
        run_dir=str(tmp_path / "runinfo"))
    serial = build_model_ring(n=4, der_lvl=2)
    d = SetupEnvMorseDriver(NATOMS)
    parallel = build_model_ring(n=4, der_lvl=None)
    parallel.task_driver = ParslTaskDriver(d)
    with parsl.load(config):
        parallel.evaluate_all_beads(der_lvl=2)
    _assert_same_beads(_bead_data(serial), _bead_data(parallel))
    assert (d.n_energy, d.n_gradient, d.n_hessian) == (0, 0, 0)   # all ran on workers
