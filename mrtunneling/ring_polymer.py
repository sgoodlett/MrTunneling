import warnings
import numpy as np
from scipy.interpolate import CubicSpline
from .constants import kb, hbar, ref_mass, au_to_amu
from .task_driver import TaskDriver
from .bead import Bead
from .utils import deprecated, ProgressBar, update_molecule
from .banded import all_eigenvalues

class RingPolymer():
    """
        Ring polymer is essentially a list of beads.
        Potential, gradient, and Hessian of the Ring Polymer are defined
        with respect to the beads and the fictitious spring forces.
    """
    def __init__(self, T:float, beads:list[Bead], task_driver:TaskDriver) -> None:
        """
            beads: list of half ring polymer mrtunneling.bead.Bead
            N: number of beads for full ring polymer
            beta: thermodynamic quantity 1/kb*T
            betaN: ring polymer beta
            task_driver: defines routines to get energies, gradients,
                and Hessians for beads
        """
        self.beads = beads # Bead 1 to N/2, indexed minus 1 bc Python
        self.N = len(self.beads) * 2
        self.T = T
        self.beta = (kb*self.T)**-1
        self.betaN = self.beta / self.N
        #self.exact_hessian = False
        self.task_driver = task_driver

    def M(self) -> np.ndarray:
        # Mass-weighting matrix
        return np.diag(np.concatenate([np.diag(bead.M) for bead in self.beads]))
            
    def Minv(self) -> np.ndarray:
        # Inverse mass-weighting matrix
        return np.diag(np.concatenate([np.diag(bead.Minv) for bead in self.beads]))

    def U(self, ref_E=0.0) -> float:
        # Half ring polymer potential
        out = 0.0
        for b, bead in enumerate(self.beads): # Sum from 1 to N
            # Bead energy from task driver
            Vx = bead.energy - ref_E
            out += Vx
            if b == 0: # Only count each "spring energy" once between each bead
                continue
            # Spring force terms
            Vharm = np.sum(bead.masses * (bead.x - self.beads[b-1].x)**2)
            Vharm /= 2*(self.betaN**2)*(hbar**2)
            out += Vharm
        return out

    def gradient(self) -> np.ndarray:
        # Gradient of half ring polymer
        prefactor = 1.0 / (self.betaN**2 * hbar**2)
        # Number of coords in mol
        lmol = len(self.beads[0])
        big_grad = np.zeros(len(self.beads)*lmol)
        for bi, bead in enumerate(self.beads):
            # Gradient of bead from task_driver
            bead_grad = np.copy(bead.gradient).flatten()
            # Spring terms
            lil_grad = np.zeros_like(bead_grad)
            if bi == 0:
                lil_grad += prefactor * (bead.x - self.beads[1].x)
            elif bi == len(self.beads) - 1:
                lil_grad += prefactor * (bead.x - self.beads[bi-1].x)
            else:
                lil_grad += prefactor * 2.0*bead.x
                lil_grad -= prefactor * self.beads[bi-1].x
                lil_grad -= prefactor * self.beads[bi+1].x
            big_grad[bi*lmol:(bi+1)*lmol] = (bead.masses * lil_grad) + bead_grad
        return big_grad
    
    def spring_subhess(self) -> np.ndarray:
        # Hessians of spring terms between adjacent beads
        A = np.eye(len(self.beads[0]))
        A *= self.beads[0].masses / (self.betaN**2 * hbar**2)
        return A

    def hessian(self) -> np.ndarray:
        # Hessian of half ring polymer
        lmol = len(self.beads[0])
        #A = np.eye(len(self.beads[0]))
        #A *= self.beads[0].masses / (self.betaN**2 * hbar**2)
        A = self.spring_subhess()
        hN = lmol * len(self.beads)
        bigHess = np.zeros((hN, hN))
        for bi, bead in enumerate(self.beads):
            pre_dstart = lmol * (bi-1)
            dstart = lmol * bi
            dend = lmol * (bi+1)
            post_dend = lmol * (bi+2)
            # Hessian of bead from task_driver
            bigHess[dstart:dend, dstart:dend] += bead.hessian
            # Spring terms
            if bi == 0:
                bigHess[dstart:dend, dstart:dend] += A
                bigHess[dend:post_dend, dstart:dend] -= A
            elif bi == len(self.beads) - 1:
                bigHess[dstart:dend, dstart:dend] += A
                bigHess[pre_dstart:dstart, dstart:dend] -= A
            else:
                bigHess[dstart:dend, dstart:dend] += 2*A
                bigHess[pre_dstart:dstart, dstart:dend] -= A
                bigHess[dend:post_dend, dstart:dend] -= A
        return bigHess

    def hessian_band(self, end_spring_factor:float=0.0,
                     mass_weight:bool=False) -> np.ndarray:
        """
            Half ring polymer Hessian (the same matrix as hessian()) in
            symmetric lower-band storage, built directly from the beads without
            forming the dense matrix:

                ab[k, j] = H[j + k, j],   k = 0 .. l,   l = 3 * natoms

            The bandwidth is l: bead blocks are full (offsets 0 .. l-1) and the
            spring coupling between neighbouring beads is diagonal (offset l).

            end_spring_factor: number of extra spring terms added to the
                diagonal blocks of the first and last bead (see
                mw_full_hess_eigenvalues).
            mass_weight: return M^-1/2 H M^-1/2 instead of H.
        """
        n, l = len(self.beads), len(self.beads[0])
        s = np.diag(self.spring_subhess()) # spring constant per coordinate
        ab = np.zeros((l + 1, n * l))
        for b, bead in enumerate(self.beads):
            n_springs = 2.0 if 0 < b < n - 1 else 1.0
            if b == 0 or b == n - 1:
                n_springs += end_spring_factor
            D = bead.hessian + np.diag(n_springs * s)
            for k in range(l): # Sub-diagonals of the bead block
                ab[k, b*l:(b+1)*l - k] = np.diagonal(D, -k)
            if b < n - 1: # Spring coupling to bead b+1
                ab[l, b*l:(b+1)*l] = -s
        if mass_weight:
            w = np.concatenate([np.diag(bead.Minv) for bead in self.beads])
            for k in range(l + 1):
                ab[k, :n*l - k] *= w[k:] * w[:n*l - k]
        return ab

    def mw_full_hess_eigenvalues(self) -> np.ndarray:
        """
            Eigenvalues (ascending) of the mass-weighted full ring polymer
            Hessian, i.e. np.linalg.eigvalsh(self.mw_full_hess()), without
            forming the dense (2 * n * l)^2 matrix.

            With the full ring ordered as the half ring followed by its copy,
            the Hessian has the form [[A, B], [B, A]], where B only couples the
            first and last bead to their copies. Its spectrum is therefore
            eig(A + B) together with eig(A - B):
                A + B: the end-bead couplings cancel the extra end springs,
                       leaving the open half chain, hessian().
                A - B: the half chain with two extra springs on each end bead.
            Both are banded, so the cost is linear in the number of beads.
        """
        sym = all_eigenvalues(self.hessian_band(0.0, mass_weight=True))
        antisym = all_eigenvalues(self.hessian_band(2.0, mass_weight=True))
        return np.sort(np.concatenate([sym, antisym]))

    def full_U(self, ref_E=0.0) -> float:
        # Full ring polymer potential
        return 2.0 * self.U(ref_E=ref_E)
    
    def full_gradient(self) -> np.ndarray:
        # Gradient of full ring polymer
        # Structured as Bead_0, Bead_1, ..., Bead_N/2-1, Bead_0, Bead_1, ..., Bead_N/2-1
        half_grad = self.gradient()
        return np.hstack((half_grad, half_grad))

    @deprecated("RingPolymer.mw_full_hess_eigenvalues (dense O(N^2) memory, O(N^3) time)")
    def full_hessian(self) -> np.ndarray:
        # Hessian of full ring polymer
        # Structured as Bead_0, Bead_1, ..., Bead_N/2-1, Bead_0, Bead_1, ..., Bead_N/2-1
        lmol = len(self.beads[0])
        A = self.spring_subhess()
        half_Hess = self.hessian()
        # Diagonal is just the half Hessians with corrections for N_0 and N_N/2-1
        half_Hess[:lmol,:lmol] += A
        half_Hess[-lmol:,-lmol:] += A
        # There are some couplings from the spring forces between the copies of N_0 and N_N/2-1 with their originals
        off_diag = np.zeros_like(half_Hess)
        off_diag[:lmol,:lmol] -= A
        off_diag[-lmol:,-lmol:] -= A
        return np.block([[half_Hess, off_diag],[off_diag, half_Hess]])

    @deprecated("RingPolymer.mw_full_hess_eigenvalues (dense O(N^2) memory, O(N^3) time)")
    def mw_full_hess(self) -> np.ndarray:
        # Mass-weighting matrix for full ring polymer Hessian
        with warnings.catch_warnings(): # Only warn once, for mw_full_hess itself
            warnings.simplefilter("ignore", FutureWarning)
            fh = self.full_hessian()
        Mweight = np.diag(np.tile(np.diag(self.Minv()), 2))
        return Mweight @ fh @ Mweight

    def evaluate_all_beads(self, der_lvl=1, update_hess=False,
                           transient=False) -> None:
        """
            For each bead, evaluate request features.
            Always evaluate energy of beads.
            For der_lvl (derivative level) greater than 0 also
                evaluate gradients.
            For der_lvl greater than 1 evaluate Hessians.
            update_hess: Whether to do a Hessian update for the beads when not
                evaluating exact Hessian
            transient: erase the progress bar when done (used inside the
                optimization loop so the per-step table stays readable)
        """
        assert type(der_lvl) == int
        if der_lvl < 0 or der_lvl > 2:
            raise ValueError("Derivative level (der_lvl) needs to be 0, 1, or 2!")
        what = ("E", "E, grad", "E, grad, Hess")[der_lvl]
        progress = ProgressBar(len(self.beads),
                               f"Evaluating {len(self.beads)} beads ({what})",
                               transient=transient)
        # Collect what each bead still needs. A quantity the bead already has
        #   is not recomputed; an exact Hessian is needed only at der_lvl 2.
        jobs, targets = [], []
        for bead in self.beads:
            request = {"energy": not bead.has_V,
                       "gradient": der_lvl >= 1 and not bead.has_grad,
                       "hessian": der_lvl == 2 and not (bead.has_hess and bead.exact_hessian)}
            if any(request.values()):
                jobs.append((bead.mol, request))
                targets.append(bead)
        # Beads are independent, so they all go to the task driver at once. A
        #   parallel driver (e.g. ParslTaskDriver) runs them concurrently.
        #   Beads with nothing to compute count as done from the start.
        n_cached = len(self.beads) - len(jobs)
        progress.update(n_cached)
        if jobs:
            results = self.task_driver.map_compute(
                jobs, callback=lambda n_done: progress.update(n_cached + n_done))
            if len(results) != len(jobs):
                raise RuntimeError(f"Task driver returned {len(results)} results "
                                   f"for {len(jobs)} beads.")
            for bead, (_, request), result in zip(targets, jobs, results):
                if request["energy"]:
                    bead.set_energy(result["energy"])
                if request["gradient"]:
                    bead.set_gradient(result["gradient"])
                if request["hessian"]:
                    bead.set_hessian(result["hessian"])
        # Hessian bookkeeping. This comes after the results are stored because
        #   the Hessian update uses each bead's new gradient.
        for bead in self.beads:
            if der_lvl == 2:
                bead.exact_hessian = True
            elif update_hess:
                bead.set_hessian(bead.update_hessian(bead.mol))
                bead.exact_hessian = False
            else:
                bead.exact_hessian = False
        progress.close()

    def double_beads(self) -> None:
        # For each bead pair, add another in the middle by interpolating attributes
        n = np.arange(len(self.beads))
        ref_mol = self.beads[0].mol
        natoms = self.beads[0].natoms
        geoms    = np.vstack([bead.mol.geometry.flatten() for bead in self.beads])
        hessians = np.vstack([bead.hessian.flatten() for bead in self.beads])
        geom_spline = CubicSpline(n, geoms)
        hess_spline = CubicSpline(n, hessians)
        new_beads = [self.beads[0]]
        for bidx in range(1,len(self.beads)):
            new_geom = geom_spline(bidx - 0.5)
            new_hess = hess_spline(bidx - 0.5)
            newBead = Bead(update_molecule(ref_mol, geometry=new_geom.reshape((natoms,3))))
            newBead._hess = new_hess.reshape((3*natoms,3*natoms))
            newBead.has_hess = True
            newBead.exact_hessian = False
            new_beads.append(newBead)
            new_beads.append(self.beads[bidx])
        self.beads = new_beads # Bead 1 to N/2, indexed minus 1 bc Python
        self.N = len(self.beads) * 2
        self.betaN = self.beta / self.N

    def align_beads(self) -> None:
        # Align the structures of the beads by translation and rotation
        for b in range(1,len(self.beads)):
            if self.beads[b].has_data:
                warnings.warn("Aligning beads with computed data will overwrite the computed data.",
                              stacklevel=2)
            self.beads[b].mol = self.beads[b].mol.align(
                self.beads[b-1].mol, atoms_map=True)[0].geometry
            
    def atom_masses(self) -> np.ndarray:
        # Atomic masses in m_e (atomic units), shape (natoms,)
        return np.asarray(self.beads[0].mol.masses) / au_to_amu

    def full_ring_geometries(self) -> list[np.ndarray]:
        # Geometries of all N beads of the full ring polymer.
        # The half ring polymer stores beads 1 to N/2; beads N/2+1 to N are the
        # same structures traversed in reverse.
        geoms = [bead.mol.geometry for bead in self.beads]
        return geoms + geoms[::-1]

    def com(self) -> np.ndarray:
        # Center of mass of the full ring polymer
        m = self.atom_masses()
        geoms = self.full_ring_geometries()
        out = np.sum([m @ g for g in geoms], axis=0)
        return out / (len(geoms) * np.sum(m))

    def moit(self) -> np.ndarray:
        # Moment of inertia tensor of the full ring polymer (all N beads) about
        # its common center of mass, in m_e * bohr^2
        c = self.com()
        m = self.atom_masses()
        I = np.zeros((3,3))
        for g in self.full_ring_geometries():
            r = g - c
            I += np.sum(m * np.sum(r*r, axis=1)) * np.eye(3) - (r.T * m) @ r
        return I


