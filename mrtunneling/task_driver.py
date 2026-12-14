from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import numpy as np
from qcelemental.models import Molecule

class TaskDriver(ABC):
    """
        Computes energies, gradients, and Hessians of molecules for the beads
        of a ring polymer.

        Subclasses must implement energy, gradient, and hessian. Each one is
        given a QCElemental molecule (geometry in bohr) and returns atomic units:
            energy:   float, Hartree
            gradient: (N,3) or (3N,) array, Hartree/bohr
            hessian:  (3N,3N) array, Hartree/bohr^2

        Gradients and Hessians must be in the frame of the molecule's own
        geometry. Many programs move a molecule to its center of mass and
        reorient it (Psi4 does so whenever it finds symmetry) and can return
        derivatives in that frame instead. Molecules from beads have fix_com
        and fix_orientation set to ask for the input frame; pass them on to
        the program. For molecules from elsewhere, utils.fix_frame(mol) sets
        them; for Psi4, mol.to_string(dtype="psi4") then includes no_com and
        no_reorient.

        Optional hooks:
            setup_env: process-wide setup, such as program options, thread
                counts, or loading a potential. ParslTaskDriver calls it on
                the worker before every task, so it must be safe to call more
                than once. Call it from __init__ as well if the driver also
                runs serially.
            compute: several quantities for one molecule. Override it to
                share work between them, for example taking the energy from a
                gradient calculation.
            map_compute: many independent compute calls. RingPolymer sends
                all the beads that need work through one map_compute call.
                The default runs them one after another; ParslTaskDriver
                runs them in parallel.
    """
    def __init__(self):
        pass

    def setup_env(self):
        pass

    @abstractmethod
    def energy(self, mol:Molecule) -> float:
        pass

    @abstractmethod
    def gradient(self, mol:Molecule) -> np.ndarray:
        pass

    @abstractmethod
    def hessian(self, mol:Molecule) -> np.ndarray:
        pass

    def compute(self, mol:Molecule, energy:bool=True, gradient:bool=False,
                hessian:bool=False) -> dict:
        """
            Compute the requested quantities for one molecule.
            Returns a dict with a key for each requested quantity:
            "energy", "gradient", "hessian".
        """
        out = {}
        if energy:
            out["energy"] = self.energy(mol)
        if gradient:
            out["gradient"] = self.gradient(mol)
        if hessian:
            out["hessian"] = self.hessian(mol)
        return out

    def map_compute(self, jobs:Sequence[tuple[Molecule, dict]],
                    callback:Callable[[int], None]|None=None) -> list[dict]:
        """
            Run compute(mol, **request) for each (mol, request) in jobs and
            return the results in the same order as jobs.
            callback(n_done) is called each time a job finishes; it is how
            RingPolymer drives its progress bar.
            The default runs the jobs one after another in this process.
        """
        results = []
        for n_done, (mol, request) in enumerate(jobs, 1):
            results.append(self.compute(mol, **request))
            if callback is not None:
                callback(n_done)
        return results
