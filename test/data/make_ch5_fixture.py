"""
Regenerate the CH5 test fixtures (needs chempotpy):

    python test/data/make_ch5_fixture.py

Writes, next to this file:
    ch5_vbmm_ts/             H + CH4 transition state on CH5_VBMM_CBG_2009
                             (energy, gradient, Hessian), as a one-bead state
    ch5_vbmm_300K_16beads/   instanton at 300 K, 16 half-ring beads (N = 32),
                             optimized and with exact bead Hessians

The tests read these with Instanton.read_state, so they run without chempotpy.
"""
import pathlib
import sys
import tempfile
import qcelemental as qcel

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))   # repository root
from test.models import (CH5VBMMDriver, CH5_TS_DIR, CH5_INSTANTON_DIR,  # noqa: E402
                         CH5_FIXTURE_T as T, CH5_FIXTURE_N_HALF as N_HALF,
                         CH5_FIXTURE_OPT_PLAN as OPT_PLAN)
import mrtunneling                                                      # noqa: E402

# Transition state of CH5_VBMM_CBG_2009 (optking, max gradient ~2e-10 Eh/bohr)
TS_XYZ = """
0 2
C     0.115521709411    -0.010438993532    -0.127035742917
H     0.627933083211    -0.965663424341    -0.011510548545
H     0.794197457884     0.833944748360    -0.005460562002
H    -0.818028899839     0.072358416243     0.899960422062
H    -0.439823309722     0.044017179220    -1.063514058055
H    -1.404056239438     0.124333688218     1.544647302464
"""


def main() -> None:
    driver = CH5VBMMDriver(attacking_H=5)
    ts_mol = qcel.models.Molecule.from_data(TS_XYZ)
    ts = mrtunneling.bead.Bead(ts_mol)
    ts.energy = driver.energy
    ts.gradient = driver.gradient
    ts.hessian = driver.hessian
    ts.exact_hessian = True
    freqs, _ = mrtunneling.proc_Hess(ts_mol, ts.hessian)
    mrtunneling.Instanton(freqs[0], T, [ts], None).save_state(CH5_TS_DIR)

    inst = mrtunneling.Instanton.initiate_from_TS(T, ts_mol, ts.hessian, N_HALF, driver)
    with tempfile.TemporaryDirectory() as tmp:
        inst.optimize(OPT_PLAN, save_dir_prefix=tmp + "/")
    inst.evaluate_all_beads(der_lvl=2)
    inst.save_state(CH5_INSTANTON_DIR)

    ts_rp = mrtunneling.FakeRingPolymer(inst, ts)
    print(f"kappa({T} K, N = {inst.N}) = {mrtunneling.kappa(inst, ts_rp):.12f}")


if __name__ == "__main__":
    main()
