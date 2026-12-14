import functools
import json
import pathlib
import sys
import warnings
import numpy as np
from qcelemental.models import Molecule
from .constants import *


# ------------------------------------------------------------ molecules
# The package works with both QCElemental molecule models: qcelemental.models.
#   Molecule (QCSchema v1, built on pydantic.v1) and, from QCElemental 0.50,
#   qcelemental.models.v2.Molecule (pydantic 2). The helpers below cover the
#   places where their APIs differ.

def update_molecule(mol:Molecule, **fields) -> Molecule:
    """
        Copy of mol with the given fields replaced, e.g.
        update_molecule(mol, geometry=new_geom). As with pydantic's copy, the
        new values are not validated: this keeps it to a few microseconds, and
        the caller is responsible for their shape and units (bohr).

        Uses model_copy (v2 molecules, and v1 molecules in QCElemental >= 0.50)
        or copy (v1 molecules in older QCElemental), so it never triggers
        pydantic's deprecation warnings.
    """
    if hasattr(mol, "model_copy"):
        return mol.model_copy(update=fields)
    return mol.copy(update=fields)

def fix_frame(mol:Molecule) -> Molecule:
    """
        Copy of mol with fix_com and fix_orientation set, telling a program
        not to move the molecule to its center of mass or reorient it. Task
        drivers must return gradients and Hessians in mol's own frame; Psi4,
        for example, reorients a molecule it finds symmetric and then returns
        derivatives in its reoriented frame. With the flags set,
        mol.to_string(dtype="psi4") includes no_com and no_reorient.
        Bead applies this to every molecule it stores.
    """
    if mol.fix_com and mol.fix_orientation:
        return mol
    return update_molecule(mol, fix_com=True, fix_orientation=True)

def read_molecule_json(path:pathlib.Path) -> Molecule:
    """
        Read a molecule saved with mol.serialize("json") (QCSchema JSON), as
        the model it was saved from: schema_version 2 is the v1 Molecule, 3 the
        v2 Molecule. Everything is kept, including isotope masses, charge,
        multiplicity, and the full precision of the geometry.
    """
    path = pathlib.Path(path)
    with open(path) as f:
        version = json.load(f).get("schema_version", 2)
    if version >= 3:
        try:
            from qcelemental.models.v2 import Molecule as MoleculeV2
        except ImportError:
            raise ImportError(f"{path} holds a QCElemental v2 molecule (schema_version "
                              f"{version}); reading it needs QCElemental 0.50 or newer.") from None
        return MoleculeV2.from_file(path, dtype="json")
    return Molecule.from_file(path, dtype="json")


def deprecated(replacement:str):
    """
        Mark a function as deprecated; calling it emits a FutureWarning naming
        the replacement. FutureWarning (not DeprecationWarning) is used because
        Python hides DeprecationWarnings raised from inside library code, so
        they would never reach a user running a script.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warnings.warn(f"{func.__qualname__} is deprecated and will be removed; "
                          f"use {replacement} instead.", FutureWarning, stacklevel=2)
            return func(*args, **kwargs)
        wrapper.__doc__ = (f"DEPRECATED: use {replacement} instead.\n\n"
                           + (func.__doc__ or ""))
        return wrapper
    return decorator

class ProgressBar:
    """
        Fixed-width progress bar that advances in whole percentage increments.

            Evaluating 100 beads (E, grad)     [##########----------]  50%

        In a terminal the bar is redrawn in place, only when the percentage
        crosses the next increment. When output is redirected to a file (where
        carriage returns would leave a mess) nothing is drawn while running and
        the completed bar is written once at the end.

        transient: erase the bar when finished (terminal) / write nothing
            (file), for bars that would otherwise clutter a step-by-step log.
    """
    def __init__(self, total:int, label:str, width:int=20, increment:int=5,
                 transient:bool=False, stream=None) -> None:
        self.total = max(int(total), 1)
        self.label = label
        self.width = width
        self.increment = increment
        self.transient = transient
        self.stream = sys.stdout if stream is None else stream
        try:
            self.interactive = self.stream.isatty()
        except (AttributeError, ValueError):
            self.interactive = False
        self._shown = -1
        self._line_len = 0
        self.update(0)

    def _line(self, pct:int) -> str:
        filled = pct * self.width // 100
        bar = "#" * filled + "-" * (self.width - filled)
        return f"  {self.label:<34s} [{bar}] {pct:3d}%"

    def update(self, done:int) -> None:
        pct = min(100, 100 * done // self.total)
        pct -= pct % self.increment
        if pct == self._shown:
            return
        self._shown = pct
        if self.interactive:
            line = self._line(pct)
            self._line_len = len(line)
            self.stream.write("\r" + line)
            self.stream.flush()

    def close(self) -> None:
        if self.interactive:
            if self.transient:
                self.stream.write("\r" + " " * self._line_len + "\r")
            else:
                self.stream.write("\r" + self._line(100) + "\n")
        elif not self.transient:
            self.stream.write(self._line(100) + "\n")
        self.stream.flush()


def proc_Hess(mol:Molecule, hessian:np.ndarray) -> tuple:
    # Get frequencies and normal modes from a Hessian
    mw = np.repeat(np.sqrt(mol.masses)**-1, 3)
    mw_hess = np.multiply(mw[:,None], np.multiply(hessian, mw[None,:]))
    fcs, nmodes = np.linalg.eigh(mw_hess)
    nmodes /= mw
    signs = np.where(fcs<0.0, -1, 1)
    freqs = np.sqrt(fcs * signs) * freq_to_hartree
    freqs *= signs
    return freqs, nmodes
