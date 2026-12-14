import functools
import sys
import warnings
import numpy as np
from qcelemental.models.molecule import Molecule
from .constants import *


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
