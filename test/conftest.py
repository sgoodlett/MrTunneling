import pytest

from .models import (MorsePairDriver, build_model_ring, load_ch5_fixture,
                     MODEL_SYMBOLS)
from mrtunneling.ring_polymer import RingPolymer
from mrtunneling.instanton import Instanton

"""
If MrTunneling not in PYTHONPATH, use python -m pytest, otherwise pytest is fine
Run all fast tests: python -m pytest
Run specific tests: python -m pytest -k "<test specifying string>"
Run all tests: python -m pytest --runslow

Slow tests (marked "slow") optimize instantons on the CH5_VBMM_CBG_2009
surface and need chempotpy; they are skipped without --runslow, and skipped
if chempotpy is not installed.
"""

def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run slow tests"
    )

def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow to run")

def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        # --runslow given in cli: do not skip slow tests
        return
    skip_slow = pytest.mark.skip(reason="need --runslow option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def model_driver():
    return MorsePairDriver(len(MODEL_SYMBOLS))

@pytest.fixture
def model_rp():
    # 6 distinct half-ring beads on the Morse model, exact Hessians, T = 300 K
    return build_model_ring(RingPolymer)

@pytest.fixture
def model_inst():
    return build_model_ring(Instanton)

@pytest.fixture
def ch5():
    # (instanton, ts_bead): converged CH5 instanton at 300 K, 16 half beads
    return load_ch5_fixture()
