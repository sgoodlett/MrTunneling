"""
    Psi4 task driver that works on Parsl workers.

    How it differs from examples/pfxns.py, and why:
      - Psi4 settings are applied in setup_env. ParslTaskDriver sends a
        pickled copy of the driver to a worker process and calls setup_env
        there before each task. Settings made only in __init__ would exist
        only in the process that created the driver.
      - The driver keeps only plain, picklable settings (strings, numbers, a
        dict), never Psi4 objects.
      - compute is overridden so a bead that needs an energy and a gradient
        gets both from one Psi4 gradient calculation instead of two SCF runs.
      - The thread count defaults to OMP_NUM_THREADS. Parsl's
        HighThroughputExecutor sets it for each worker when cpu_affinity is
        used, so each Psi4 calculation uses exactly the cores of its worker.
      - Every geometry goes to Psi4 with no_com and no_reorient (fix_frame).
        Without them, Psi4 reorients a molecule it finds symmetric and
        returns the gradient and Hessian in its reoriented frame instead of
        the molecule's.

    This file must be importable on the workers, so keep the driver here and
    not in the run script (see README.md, "Writing a driver for Parsl").
"""
import os
import psi4
from mrtunneling import TaskDriver
from mrtunneling.utils import fix_frame


class PsiRunner(TaskDriver):
    def __init__(self, method:str="scf", options:dict|None=None,
                 memory:str="500 MB", nthreads:int|None=None) -> None:
        """
            method: Psi4 method string, e.g. "scf", "mp2", "b3lyp"
            options: Psi4 options; default UHF/STO-3G as in examples/pfxns.py
            memory: Psi4 memory per calculation (per worker)
            nthreads: threads per calculation. None: OMP_NUM_THREADS of the
                process running the calculation, or 1 if it is not set.
        """
        super().__init__()
        self.method = method
        self.options = {"reference": "uhf", "basis": "sto-3g"} if options is None else dict(options)
        self.memory = memory
        self.nthreads = nthreads
        # Also set up this process, so the driver works without Parsl
        self.setup_env()

    def setup_env(self) -> None:
        # Runs before every task on a worker, so it must be safe to repeat
        psi4.core.be_quiet()
        psi4.set_memory(self.memory, quiet=True)
        nthreads = self.nthreads or int(os.environ.get("OMP_NUM_THREADS", "1"))
        psi4.set_num_threads(nthreads, quiet=True)
        psi4.core.clean_options()
        psi4.set_options(self.options)

    def _run(self, kind:str, mol):
        # kind: "energy", "gradient", or "hessian". Returns (result, wavefunction).
        psi4.geometry(fix_frame(mol).to_string(dtype="psi4"))
        try:
            return getattr(psi4, kind)(self.method, return_wfn=True)
        finally:
            psi4.core.clean()   # remove scratch files; workers live for many tasks

    def energy(self, mol) -> float:
        return self._run("energy", mol)[0]

    def gradient(self, mol):
        return self._run("gradient", mol)[0].to_array()

    def hessian(self, mol):
        return self._run("hessian", mol)[0].to_array()

    def compute(self, mol, energy:bool=True, gradient:bool=False,
                hessian:bool=False) -> dict:
        out = {}
        if gradient:
            G, wfn = self._run("gradient", mol)
            out["gradient"] = G.to_array()
            if energy:
                out["energy"] = wfn.energy()     # same SCF, no extra calculation
        if hessian:
            out["hessian"] = self.hessian(mol)
        if energy and "energy" not in out:
            out["energy"] = self.energy(mol)
        return out
