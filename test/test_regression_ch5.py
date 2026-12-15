"""
End-to-end regression tests on H + CH4 (CH5_VBMM_CBG_2009 surface): optimize
instantons from the transition state and compare kappa with published values.

Slow; run with  python -m pytest --runslow . Needs chempotpy.
"""
import io
import contextlib
import numpy as np
import pytest

pytest.importorskip("chempotpy")

from mrtunneling.instanton import Instanton
from mrtunneling.fake_ring_polymer import FakeRingPolymer
from mrtunneling.partition_functions import kappa
from .models import (CH5VBMMDriver, load_ch5_fixture, IPI_KAPPA_CBE,
                     CH5_FIXTURE_T, CH5_FIXTURE_N_HALF, CH5_FIXTURE_OPT_PLAN)
from .test_partition_functions import KAPPA_CH5_FIXTURE


def _optimized_kappa(T, n_half, tmp_path, plan=CH5_FIXTURE_OPT_PLAN):
    _, ts = load_ch5_fixture()
    inst = Instanton.initiate_from_TS(T, ts.mol, ts.hessian, n_half, CH5VBMMDriver())
    with contextlib.redirect_stdout(io.StringIO()):
        assert inst.optimize(dict(plan, save_every=1000), save_dir_prefix=str(tmp_path) + "/") == 0
        inst.evaluate_all_beads(der_lvl=2)
    return kappa(inst, FakeRingPolymer(inst, ts))


@pytest.mark.slow
def test_fixture_reproduces_from_transition_state(tmp_path):
    # The stored 16-bead instanton is what the current code produces
    k = _optimized_kappa(CH5_FIXTURE_T, CH5_FIXTURE_N_HALF, tmp_path)
    assert np.isclose(k, KAPPA_CH5_FIXTURE, rtol=1e-7)


@pytest.mark.slow
@pytest.mark.parametrize("T, n_half", [(300.0, 32), (200.0, 100)])
def test_kappa_matches_ipi(T, n_half, tmp_path):
    # Kapil et al., Comput. Phys. Commun. 236, 214 (2019), Table 1: ring-polymer
    # instanton kappa_tun for H + CH4 on the CBE potential
    k = _optimized_kappa(T, n_half, tmp_path)
    assert abs(k / IPI_KAPPA_CBE[T] - 1) < 0.01, f"kappa({T} K) = {k}, i-PI {IPI_KAPPA_CBE[T]}"
