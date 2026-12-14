from __future__ import annotations
import pathlib
import warnings
import numpy as np
from copy import deepcopy
import re
import scipy
import qcelemental as qcel
from qcelemental.models import Molecule
from .constants import hbar, h2cm, kb, au_to_amu, ref_mass
from .utils import proc_Hess, deprecated, update_molecule, read_molecule_json
from .banded import lowest_eigenpairs, solve_shifted
from .task_driver import TaskDriver
from .bead import Bead
from .ring_polymer import RingPolymer
#from .partition_functions import trans_pfxn, rot_pfxn, vib_pfxn_R, vib_pfxn_inst

class Instanton(RingPolymer):

    _default_opt_plan = {
        "step_limit": 0.1,
        "max_iter": 50,
        "grad_rms_convergence": 1e-3,
        "grad_max_convergence": 1e-3,
        "step_rms_convergence": 1e-2,
        "step_max_convergence": 1e-2,
        "hess_every": 10,
        "opt_method": "nr",
        "trust_radius": 0.3,
        "tr_scale_factor": 2.0,
        "tr_lower_bound": 0.0,
        "tr_upper_bound": 2.0,
        "tr_good_step_lower": 0.25,
        "tr_good_step_upper": 1.75,
        "save_every": 1, # Save state every n optimization steps (converged/final step always saved)
    }

    def __init__(self, wb:float, T:float, beads:list[Bead], 
                 task_driver:TaskDriver, restart_at=0, align=False) -> None:
        self.wb = wb
        #self.rate_convergence = 1e-2
        self.restart_at = restart_at
        self.working_dir = pathlib.Path.cwd()
        super().__init__(T, beads, task_driver)
        if align:
            self.align_beads()

    def crossover_T(self) -> float:
        # Crossover temperature, don't run instantons above this temperature
        return hbar * np.abs(self.wb) / (2*np.pi*kb)

    # Columns of the per-step optimization table
    _conv_keys = ("rms_step", "max_step", "rms_grad", "max_grad")
    _conv_labels = ("RMS step", "max step", "RMS grad", "max grad")

    def _print_step_header(self) -> None:
        crit = (self.step_rms_convergence, self.step_max_convergence,
                self.grad_rms_convergence, self.grad_max_convergence)
        #head = f"  {'step':>6} {'lambda':>10} {'h_1':>10} {'h_2':>10} |" \
        #       + "".join(f" {lab:>10}" for lab in self._conv_labels)
        head = f"  {'step':>6}" \
               + "".join(f" {lab:>10}" for lab in self._conv_labels)
        print(head)
        #print(f"  {'target':>6} {'':>10} {'':>10} {'':>10} |"
        #      + "".join(f" {c:>9.2e} " for c in crit))
        print(f"  {'target':>6} "
              + "".join(f" {c:>9.2e} " for c in crit))
        print("  " + "-" * (len(head) - 2))

    def _print_step_row(self, step_number:int) -> None:
        info = getattr(self, "step_info", None) or {}
        def num(key):
            return f" {info[key]:>10.2e}" if key in info else f" {'':>10}"
        conv = self.convergence_info
        cols = "".join(f" {conv[k]:>9.2e}{'*' if conv[k + '_ok'] else ' '}"
                       for k in self._conv_keys)
        #print(f"  {step_number:>6}{num('lambda')}{num('h_1')}{num('h_2')} |{cols}", flush=True)
        print(f"  {step_number:>6} {cols}", flush=True)

    def optimize(self, opt_plan:dict, save_dir_prefix="", print_opt_plan=True) -> int:
        self.old_Hevals = None
        self.old_Hevecs = None
        self.read_opt_plan(opt_plan, print_out=print_opt_plan)
        # Compute exact Hessian for first step
        self.evaluate_all_beads(der_lvl=2)
        self.save_state(save_dir_prefix + f"step_{self.restart_at}")
        self._print_step_header()
        for iter in range(1,self.max_iter):
            self.step_info = {}
            # Calculate step
            if self.opt_method == "nr":
                step = self.take_step_NR()
                # Demass weight step
                #step = self.Minv() @ h
                # Scale down step
                if np.max(np.abs(step)) > self.step_limit:
                    step *= self.step_limit / np.max(np.abs(step))
            elif self.opt_method in ("evf", "evf_dense"):
                # "evf_dense" selects the deprecated dense implementation
                take_step = self.take_step_EF if self.opt_method == "evf" else self.take_step_EF_dense
                good, step = take_step()
                if not good:
                    print("  ! Step rejected: recomputing exact Hessians and retrying")
                    self.evaluate_all_beads(der_lvl=2, transient=True)
                    good, step = take_step()
                    if not good:
                        raise RuntimeError("Eigenvector-following step rejected again "
                                           "after recomputing exact Hessians.")
                #step = self.Minv() @ h
                # Scale down step
                if np.max(np.abs(step)) > self.step_limit:
                    step *= self.step_limit / np.max(np.abs(step))
            elif self.opt_method == "rnr":
                step = self.take_step_RNR()
            else:
                raise ValueError(f"Unrecognized optimization algorithm: {self.opt_method}")

            # Apply step to bead geoms
            new_bead_steps = step.reshape((-1, self.beads[0].natoms, 3))
            for b,bead in enumerate(self.beads):
                new_geom_i = bead.mol.geometry + new_bead_steps[b]
                bead.update(new_geom_i)
            
            # Evaluate new beads
            if self.do_exact_hess_updates and iter % self.hess_every == 0:
                self.evaluate_all_beads(der_lvl=2, transient=True)
            else:
                self.evaluate_all_beads(der_lvl=1, update_hess=True, transient=True)

            # Check for convergence and save. Always save the converged and the
            # last allowed step so a restart point exists.
            converged = self.check_convergence(step, self.gradient())
            self._print_step_row(iter + self.restart_at)
            if converged or iter % self.save_every == 0 or iter == self.max_iter - 1:
                self.save_state(save_dir_prefix + f"step_{iter+self.restart_at}")
            if converged:
                print(f"  Converged after {iter} steps (* = criterion met).")
                return 0
        raise Exception("Max number of iterations reached without convergence!")

    def read_opt_plan(self, opt_plan:dict, print_out=False) -> None:
        # Get relevant optimization settings
        new_opt_plan = self._default_opt_plan.copy()
        invalid = set(opt_plan.keys()) - set(self._default_opt_plan.keys())
        if invalid:
            raise ValueError(f"Invalid config options: {invalid}")
        # Override with provided values
        new_opt_plan.update(opt_plan)
        # Set as attributes
        for key, value in new_opt_plan.items():
            setattr(self, key, value)
        # Print settings, three per line
        if print_out:
            print(f"\nInstanton optimization: {len(self.beads)} half-ring beads "
                  f"(N = {self.N}), T = {self.T:.1f} K")
            print("  OPTIMIZATION SETTINGS:")
            def fmt(v):
                return f"{v:.2e}" if isinstance(v, float) else str(v)
            items = [f"{k:<20s} {fmt(v):<9s}" for k, v in new_opt_plan.items()]
            for i in range(0, len(items), 3):
                print("  " + "   ".join(items[i:i+3]).rstrip())
            print("\n")
        if not isinstance(self.save_every, int) or self.save_every < 1:
            raise ValueError(f"save_every must be a positive integer, got {self.save_every}")
        if self.hess_every < 1:
            self.do_exact_hess_updates = False
        else:
            self.do_exact_hess_updates = True

    def take_step_NR(self) -> np.ndarray:
        # Newton-Raphson
        # Assume n, and n,n for grad and hess shapes
        g = self.gradient()
        n = len(g)
        eps = 0.028 # 0.1 Eh/Ang^2 as defined by Richardson
        H = self.hessian() + eps*np.eye(n)
        h = -1.0 * np.linalg.pinv(H, hermitian=True) @ g
        return h

    def take_step_EF(self) -> tuple[bool, np.ndarray]:
        """
            Eigenvector-following step, using the banded half ring polymer
            Hessian. Gives the same step as take_step_EF_dense:

                h = sum_i alpha F_i / (lambda - h_i) v_i = alpha (lambda I - H)^-1 g

            so only the two lowest eigenvalues (to choose alpha and lambda), one
            banded linear solve, and the lowest eigenvector (for the overlap
            check) are needed, instead of a full diagonalization.
        """
        g = self.gradient()
        ab = self.hessian_band()
        Heval, vecs = lowest_eigenpairs(ab, k=2, vec_index=(0,))
        v0 = vecs[0]

        # Check H
        if self.old_Hevals is None or self.old_Hevecs is None:
            pass
        else:
            if np.isclose(self.old_Hevals[1], 0, atol=1e-5) and Heval[1] < -1:
                print(f"  ! Hessian eigenvalues exploded (h_2 = {Heval[1]:.2e})")
                return False, None
            evec_overlap = self.old_Hevecs[:, 0] @ v0
            if np.abs(evec_overlap) < 0.8:
                print(f"  ! Lowest Hessian eigenvector changed (overlap with previous step {evec_overlap:+.3f})")

        # Save the relevant eigenpairs. Only the lowest eigenvector is used:
        # the second eigenvalue lies among the near-degenerate zero modes, so
        # its eigenvector is not well defined.
        self.old_Hevals = Heval[0:2]
        self.old_Hevecs = v0[:, None]

        if (Heval[0]/2.0) < Heval[1]:
            alpha = 1.0
            labda = (Heval[0] + 2*Heval[1]) / 4.0
        else:
            alpha = (Heval[0] - Heval[1]) / Heval[1]
            labda = (Heval[0] + 3*Heval[1]) / 4.0
        # Reported in the optimization table
        self.step_info = {"lambda": labda, "h_1": Heval[0], "h_2": Heval[1]}
        h = solve_shifted(ab, labda, alpha * g)
        return True, h

    @deprecated("Instanton.take_step_EF (dense O(N^3) diagonalization every step)")
    def take_step_EF_dense(self) -> tuple[bool, np.ndarray]:
        g = self.gradient()
        H = self.hessian()
        Heval, Hevec = np.linalg.eigh(H)

        # Check H
        if self.old_Hevals is None or self.old_Hevecs is None:
            pass
        else:
            if np.isclose(self.old_Hevals[1], 0, atol=1e-5) and Heval[1] < -1:
                print(f"  ! Hessian eigenvalues exploded (h_2 = {Heval[1]:.2e})")
                return False, None
            evec_overlap = self.old_Hevecs.T @ Hevec[:,0:2]
            if np.abs(evec_overlap[0,0]) < 0.8:
                print(f"  ! Lowest Hessian eigenvector changed (overlap with previous step {evec_overlap[0,0]:+.3f})")

        # Save the two relevant eigenpairs
        self.old_Hevals = Heval[0:2]
        self.old_Hevecs = Hevec[:,0:2]

        F = g @ Hevec
        if (Heval[0]/2.0) < Heval[1]:
            alpha = 1.0
            labda = (Heval[0] + 2*Heval[1]) / 4.0
        else:
            alpha = (Heval[0] - Heval[1]) / Heval[1]
            labda = (Heval[0] + 3*Heval[1]) / 4.0
        # Reported in the optimization table
        self.step_info = {"lambda": labda, "h_1": Heval[0], "h_2": Heval[1]}
        xi = alpha * F / (labda - Heval)
        h = xi @ Hevec.T
        return True, h

    def check_convergence(self, step:np.ndarray, grad:np.ndarray) -> bool:
        n = self.beads[0].natoms * len(self.beads)
        step_norm = np.linalg.norm(step) / np.sqrt(n)
        grad_norm = np.linalg.norm(grad) / np.sqrt(n)
        max_step = np.max(np.abs(step))
        max_grad = np.max(np.abs(grad))
        rms_step_chk = step_norm < self.step_rms_convergence
        rms_grad_chk = grad_norm < self.grad_rms_convergence
        max_step_chk = max_step  < self.step_max_convergence
        max_grad_chk = max_grad  < self.grad_max_convergence
        # Reported in the optimization table
        self.convergence_info = {
            "rms_step": step_norm, "rms_step_ok": rms_step_chk,
            "max_step": max_step,  "max_step_ok": max_step_chk,
            "rms_grad": grad_norm, "rms_grad_ok": rms_grad_chk,
            "max_grad": max_grad,  "max_grad_ok": max_grad_chk,
        }
        if rms_step_chk and rms_grad_chk and max_step_chk and max_grad_chk:
            return True
        else:
            return False

    @classmethod
    def initiate_from_TS(cls, T:float, TSmol:Molecule, TShess:np.ndarray, 
                         Nbeads:int, task_driver:TaskDriver,
                           delta=0.1) -> Instanton:
        """
            Initiate ring polymer from a transition state structure and Hessian
            T: Temperature
            TSmol: QCElemental molecule for transition state
            TShess: Hessian at transition state (3N,3N) np.array
            Nbeads: Initial number of beads
            task_driver: Functions for getting energies, gradients, and Hessians
            delta: Step scale from transition state coordinates for new beads
        """
        # Do Hessian analysis on TShess
        freqs, nmodes = proc_Hess(TSmol, TShess)
        if freqs[0] > 0.0:
            raise ValueError("Imaginary mode has positive frequency!")
        print(f"Selecting mode with frequency {freqs[0]*h2cm:5.2f} cm-1")
        qi = nmodes[:,0] # Imaginary freq mode is assumed to be the largest negative freq
        geoms = []
        # Make half of ring polymer, the other half wraps back around and is equivalent
        # Nbeads = N/2
        for i in range(Nbeads):
            pf = delta * np.cos(np.pi*i/(Nbeads-1)) # Go from +q_i to -q_i once
            newgeom = TSmol.geometry + pf * qi.reshape(*TSmol.geometry.shape)
            mol_i = update_molecule(TSmol, geometry=newgeom)
            geoms.append(mol_i)
        beads = [Bead(g) for g in geoms]
        return cls(freqs[0], T, beads, task_driver, align=True)

    def save_state(self, dirname:str) -> None:
        # Save data to directory: dirname
        d = pathlib.Path(dirname)
        d.mkdir(parents=True, exist_ok=True)
        # Format each bead once; the same text goes to all_structs.xyz and bead_i.mol
        xyzs = [str(bead) for bead in self.beads]
        self.write_to_mXYZ(d / "all_structs.xyz", xyzs)
        for b, bead in enumerate(self.beads):
            bead.write(d, b, xyz=xyzs[b])
        with open(d / "other_data.dat", "w") as f:
            f.write(f"wb:{self.wb}\n")
            f.write(f"T:{self.T}")

    def write_to_mXYZ(self, fn:str, xyzs:list[str]|None=None) -> None:
        # Write an XYZ file with all of the beads
        if xyzs is None:
            xyzs = [str(i) for i in self.beads]
        with open(f"{fn}", "w") as f:
            f.write("\n>\n".join(xyzs))
    
    @classmethod
    def read_state(cls, restart_dir:str) -> Instanton:
        # Load previous instanton data for restarting
        p = pathlib.Path(restart_dir)
        # Read instanton conditions
        with open(p / "other_data.dat", "r") as f:
            s = f.read()
        wb = float(re.search(r"wb:(-?\d+\.\d+)", s).groups()[0])
        T = float(re.search(r"T:(-?\d+\.\d+)", s).groups()[0])
        # Read beads and their previous state
        nbeads = len([i for i in p.iterdir() if i.suffix == ".mol"])
        # bead_i.json holds the full molecule. Directories saved by earlier
        #   versions only have the XYZ in bead_i.mol, which loses isotope
        #   masses, charge, and multiplicity, and rounds the geometry.
        from_xyz = [i for i in range(nbeads) if not (p / f"bead_{i}.json").exists()]
        if from_xyz:
            warnings.warn(f"{p}: no bead_<i>.json for {len(from_xyz)} of {nbeads} beads, so their "
                          "molecules are read from the XYZ in bead_<i>.mol: default isotope "
                          "masses, charge, and multiplicity, and geometries rounded to 1e-8 bohr.",
                          stacklevel=2)
        beads = []
        for i in range(nbeads):
            # Read mol and energy
            if i in from_xyz:
                qcmol = qcel.models.Molecule.from_file(p / f"bead_{i}.mol")
            else:
                qcmol = read_molecule_json(p / f"bead_{i}.json")
            E = np.loadtxt(p / f"bead_{i}.mol", skiprows=1, max_rows=1)
            b = Bead(qcmol)
            if E == 0.0:
                pass
            else:
                b._V = E
                b.has_V = True
            # Read gradient
            if (p / f"bead_{i}.grad").exists():
                b._grad = np.loadtxt(p / f"bead_{i}.grad")
                b.has_grad = True
            # Read Hessian
            if (p / f"bead_{i}.hess").exists():
                b._hess = np.loadtxt(p / f"bead_{i}.hess")
                b.has_hess = True
            beads.append(b)
        return cls(wb, T, beads, None)

    @classmethod
    def restart(cls, restart_dir:str, task_driver:TaskDriver, temp=None, 
                restart_at=0) -> Instanton:
        # Set up instanton for restarting
        #ra = int(restart_dir.strip("step_")) + 1
        # NEW
        c = cls.read_state(restart_dir)
        if temp is not None:
            c.T = temp
        c.task_driver = task_driver
        c.restart_at = restart_at
        return c

        #p = pathlib.Path(restart_dir)
        ## Read instanton conditions
        #with open(p / "other_data.dat", "r") as f:
        #    s = f.read()
        #wb = float(re.search(r"wb:(-?\d+\.\d+)", s).groups()[0])
        #if temp is None:
        #    T = float(re.search(r"T:(-?\d+\.\d+)", s).groups()[0])
        #else:
        #    T = temp
        ## Read beads and their previous state
        #nbeads = len([i for i in p.iterdir() if i.suffix == ".mol"])
        #beads = []
        #for i in range(nbeads):
        #    # Read mol and energy
        #    qcmol = qcel.models.Molecule.from_file(p / f"bead_{i}.mol")
        #    E = np.loadtxt(p / f"bead_{i}.mol", skiprows=1, max_rows=1)
        #    b = Bead(qcmol)
        #    if E == 0.0:
        #        pass
        #    else:
        #        b._V = E
        #        b.has_V = True
        #    # Read gradient
        #    if (p / f"bead_{i}.grad").exists():
        #        b._grad = np.loadtxt(p / f"bead_{i}.grad")
        #        b.has_grad = True
        #    # Read Hessian
        #    if (p / f"bead_{i}.hess").exists():
        #        b._hess = np.loadtxt(p / f"bead_{i}.hess")
        #        b.has_hess = True
        #    beads.append(b)
        #return cls(wb, T, beads, task_driver, restart_at=ra)

 