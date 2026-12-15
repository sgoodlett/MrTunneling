"""
Model task drivers and builders shared by the test suite.

MorsePairDriver is a sum of Morse pair potentials with exact (analytic) energy,
gradient, and Hessian. It is translation- and rotation-invariant like a real
potential energy surface, cheap, and needs no electronic structure code, so
most tests use it.

CH5VBMMDriver wraps the CH5_VBMM_CBG_2009 surface from chempotpy for the
regression tests against published instanton results. It needs chempotpy.
"""
import pathlib
import warnings
import numpy as np
import qcelemental as qcel
from mrtunneling.task_driver import TaskDriver
from mrtunneling.bead import Bead
from mrtunneling.ring_polymer import RingPolymer
from mrtunneling.instanton import Instanton

DATA_DIR = pathlib.Path(__file__).parent / "data"
CH5_TS_DIR = DATA_DIR / "ch5_vbmm_ts"
CH5_INSTANTON_DIR = DATA_DIR / "ch5_vbmm_300K_16beads"

# Settings used to optimize the stored CH5 instanton (test/data/make_ch5_fixture.py)
CH5_FIXTURE_T = 300.0
CH5_FIXTURE_N_HALF = 16
CH5_FIXTURE_OPT_PLAN = {"step_limit": 0.05, "max_iter": 100, "hess_every": 0, "opt_method": "evf",
                        "grad_rms_convergence": 1e-8, "grad_max_convergence": 1e-8,
                        "step_rms_convergence": 1e-7, "step_max_convergence": 1e-7}

# kappa_tun for H + CH4 on the CBE (= CH5_VBMM_CBG_2009) surface,
# Kapil et al., Comput. Phys. Commun. 236, 214 (2019), Table 1
IPI_KAPPA_CBE = {150.0: 94992.0, 200.0: 190.3, 250.0: 18.94, 300.0: 9.75}


class MorsePairDriver(TaskDriver):
    """
        V = sum_{i<j} D_ij (1 - exp(-a_ij (r_ij - r0_ij)))^2, in Hartree and bohr.
        Every pair gets slightly different parameters so the model has no
        accidental symmetry.
    """
    def __init__(self, natoms:int) -> None:
        super().__init__()
        self.pairs = [(i, j) for i in range(natoms) for j in range(i + 1, natoms)]
        k = np.arange(len(self.pairs))
        self.D = 0.10 + 0.01 * k
        self.a = 1.00 + 0.05 * k
        self.r0 = 2.00 + 0.10 * k
        self.n_energy = self.n_gradient = self.n_hessian = 0

    def _pair_terms(self, geom):
        for p, (i, j) in enumerate(self.pairs):
            d = geom[i] - geom[j]
            r = np.linalg.norm(d)
            e = np.exp(-self.a[p] * (r - self.r0[p]))
            V = self.D[p] * (1.0 - e)**2
            dV = 2.0 * self.a[p] * self.D[p] * e * (1.0 - e)
            d2V = 2.0 * self.a[p]**2 * self.D[p] * e * (2.0 * e - 1.0)
            yield i, j, d, r, V, dV, d2V

    def energy(self, mol) -> float:
        self.n_energy += 1
        return float(sum(t[4] for t in self._pair_terms(np.asarray(mol.geometry))))

    def gradient(self, mol) -> np.ndarray:
        self.n_gradient += 1
        geom = np.asarray(mol.geometry)
        g = np.zeros_like(geom)
        for i, j, d, r, V, dV, d2V in self._pair_terms(geom):
            g[i] += dV * d / r
            g[j] -= dV * d / r
        return g

    def hessian(self, mol) -> np.ndarray:
        self.n_hessian += 1
        geom = np.asarray(mol.geometry)
        n = geom.size
        H = np.zeros((n, n))
        for i, j, d, r, V, dV, d2V in self._pair_terms(geom):
            u = d / r
            K = d2V * np.outer(u, u) + (dV / r) * (np.eye(3) - np.outer(u, u))
            si, sj = slice(3*i, 3*i + 3), slice(3*j, 3*j + 3)
            H[si, si] += K
            H[sj, sj] += K
            H[si, sj] -= K
            H[sj, si] -= K
        return H


class SetupEnvMorseDriver(MorsePairDriver):
    """
        MorsePairDriver that refuses to compute until setup_env has run in the
        current copy, and forgets that it ran when pickled, like a driver
        whose potential can't be pickled and has to be rebuilt on each worker.
    """
    def __init__(self, natoms:int) -> None:
        super().__init__(natoms)
        self._ready = False

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_ready"] = False
        return state

    def setup_env(self) -> None:
        self._ready = True

    def _pair_terms(self, geom):
        if not self._ready:
            raise RuntimeError("setup_env was not called before computing")
        return super()._pair_terms(geom)


class CH5VBMMDriver(TaskDriver):
    """
        CH5_VBMM_CBG_2009 called directly with the atom order its Fortran
        expects (H, C, H, H, H, attacking H). chempotpy's own wrapper puts the
        attacking H first, which distorts the surface.
        attacking_H: index of the attacking H in the molecule.
    """
    def __init__(self, attacking_H:int=5) -> None:
        super().__init__()
        import importlib
        self._pes = importlib.import_module("chempotpy.CH5.CH5_VBMM_CBG_2009").pes
        self.attacking_H = attacking_H

    def _evaluate(self, mol):
        xyz = np.asarray(mol.geometry).reshape(-1, 3) * qcel.constants.bohr2angstroms
        symbols = list(mol.symbols)
        c = symbols.index("C")
        hs = [i for i in range(len(symbols)) if i not in (c, self.attacking_H)]
        order = [hs[0], c, hs[1], hs[2], hs[3], self.attacking_H]
        v, g, _ = self._pes(xyz[order], 1) # eV, eV/Angstrom
        g_mol = np.zeros((len(order), 3))
        g_mol[order] = g[0]
        E = v[0] / qcel.constants.hartree2ev
        G = g_mol * qcel.constants.bohr2angstroms / qcel.constants.hartree2ev
        return E, G

    def energy(self, mol) -> float:
        return self._evaluate(mol)[0]

    def gradient(self, mol) -> np.ndarray:
        return self._evaluate(mol)[1]

    def hessian(self, mol, h:float=1e-5) -> np.ndarray:
        # Central differences of the analytic gradient
        x = np.asarray(mol.geometry).flatten()
        H = np.zeros((x.size, x.size))
        for i in range(x.size):
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            gp = self.gradient(mol.copy(update={"geometry": xp.reshape(-1, 3)})).flatten()
            gm = self.gradient(mol.copy(update={"geometry": xm.reshape(-1, 3)})).flatten()
            H[:, i] = (gp - gm) / (2 * h)
        return H


# Base geometry (bohr) for the model: four distinct elements, no symmetry
MODEL_SYMBOLS = ["C", "H", "O", "N"]
MODEL_GEOM = np.array([[ 0.00,  0.00,  0.00],
                       [ 2.05,  0.10, -0.20],
                       [-0.30,  2.40,  0.35],
                       [ 0.40, -0.60,  2.50]])


def model_molecule(geom:np.ndarray=MODEL_GEOM) -> qcel.models.Molecule:
    return qcel.models.Molecule(symbols=MODEL_SYMBOLS, geometry=np.asarray(geom),
                                fix_com=True, fix_orientation=True)


def model_bead_geometries(n:int, seed:int=0, scale:float=0.08) -> list[np.ndarray]:
    # A smooth path of n distinct geometries around MODEL_GEOM
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(MODEL_GEOM.shape)
    noise = rng.standard_normal((n,) + MODEL_GEOM.shape)
    return [MODEL_GEOM + scale * np.cos(np.pi * b / max(n - 1, 1)) * direction
            + 0.2 * scale * noise[b] for b in range(n)]


def build_model_ring(cls=RingPolymer, n:int=6, T:float=300.0, der_lvl:int=2,
                     seed:int=0, identical:bool=False):
    """
        Ring polymer (or Instanton) of n half-ring beads on the Morse model,
        evaluated to der_lvl. identical=True puts every bead at MODEL_GEOM
        (a collapsed ring polymer).
    """
    driver = MorsePairDriver(len(MODEL_SYMBOLS))
    geoms = [MODEL_GEOM] * n if identical else model_bead_geometries(n, seed)
    beads = [Bead(model_molecule(g)) for g in geoms]
    if cls is Instanton:
        rp = Instanton(-0.005, T, beads, driver)
    else:
        rp = cls(T, beads, driver)
    if der_lvl is not None:
        rp.evaluate_all_beads(der_lvl=der_lvl)
    return rp


def load_ch5_fixture():
    """
        Converged H + CH4 instanton on CH5_VBMM_CBG_2009 at 300 K (16 half-ring
        beads, exact Hessians) and the transition state bead, as written by
        test/data/make_ch5_fixture.py. No chempotpy needed.
    """
    # The fixture directories predate bead_i.json, so read_state reads the XYZ
    #   files and warns. Nothing is lost here: CH5 is neutral, a doublet (the
    #   default), and has no isotope labels.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*no bead_<i>.json", category=UserWarning)
        inst = Instanton.read_state(CH5_INSTANTON_DIR)
        ts = Instanton.read_state(CH5_TS_DIR).beads[0]
    for bead in inst.beads:
        bead.exact_hessian = True
    return inst, ts
