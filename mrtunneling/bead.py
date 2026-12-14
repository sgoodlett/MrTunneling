import pathlib
import numpy as np
import qcelemental as qcel
from collections.abc import Callable
from qcelemental.models import Molecule
from .constants import au_to_amu, ref_mass
from .utils import update_molecule


def _write_array_txt(path:pathlib.Path, arr:np.ndarray) -> None:
    """
        Byte-identical to np.savetxt(path, arr) for a 1D or 2D float array
        ('%.18e', space-delimited, one row per line, a 1D array written as a
        column), but formats the whole array in one operation instead of
        row by row.
    """
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    row = " ".join(["%.18e"] * a.shape[1]) + "\n"
    with open(path, "w") as f:
        f.write((row * a.shape[0]) % tuple(a.ravel()))

class Bead():
    def __init__(self, mol:Molecule) -> None:
        """
            mol: QCElemental molecule (v1 or v2 model), structures are
                currently always assuming Cartesian coordinates. The bead
                stores a copy with fix_com and fix_orientation set, since its
                gradient and Hessian must be in the frame of its geometry (see
                utils.fix_frame), and with its own read-only geometry array.
            _V: Energy of mol
            _grad: Gradient of mol in Cartesian coords (3N,) np.array
            _hess: Hessian of mol in Cartesian coords (3N,3N) np.array
            _old...: Storing old values for Hessian updates
            has_...: Used to check if values are already known
            exact_hessian: Did we compute a Hessian or use an approximate one?
            masses: Nuclear masses in m_e (3N,) np.array
            natoms: Number of atoms
            M: Mass-weighting matrix (3N,3N) np.array
            Minv: Inverse mass-weighting matrix (3N,3N) np.array
        """
        self.natoms = len(mol.symbols)
        self._mol = update_molecule(mol, fix_com=True, fix_orientation=True,
                                    geometry=self._own_geometry(mol.geometry))
        self._V = None
        self._grad = None
        self._hess = None
        self._oldmol = None
        self._oldV = None
        self._oldgrad = None
        self._oldhess = None
        self.has_V = False
        self.has_grad = False
        self.has_hess = False
        self.exact_hessian = False
        self.masses = np.repeat(self.mol.masses, 3) / au_to_amu # 3N Masses in m_e
        self.M    = np.diag(np.sqrt(self.masses / ref_mass))
        self.Minv = np.diag(np.sqrt(self.masses / ref_mass)**-1)

    def _own_geometry(self, geom:np.ndarray) -> np.ndarray:
        """
            geom as the bead's own read-only (natoms, 3) float array, in bohr.
            Accepts (natoms, 3) or flat (3 * natoms,). The copy means later
            changes to the caller's array cannot move the bead, and read-only
            means a geometry change has to go through the mol setter, which
            clears the energy, gradient, and Hessian.
        """
        g = np.array(geom, dtype=float)
        if g.shape not in ((self.natoms, 3), (3 * self.natoms,)):
            raise ValueError(f"Geometry of shape {g.shape} does not fit a bead of {self.natoms} "
                             f"atoms; expected ({self.natoms}, 3) or ({3 * self.natoms},).")
        g = g.reshape(self.natoms, 3)
        g.flags.writeable = False
        return g

    def __str__(self) -> str:
        """
            XYZ text of the bead (Angstrom) with the energy on the comment line.

            Formatted directly rather than through Molecule.to_string("xyz"),
            which re-validates the molecule on every call and dominated the time
            spent saving optimization steps. The output is byte-identical to the
            to_string version: element left-justified in 17 characters, then
            coordinates as {:>17.12f}, joined by two spaces.
        """
        mol = self._mol
        geom = np.asarray(mol.geometry).reshape(-1, 3) * qcel.constants.bohr2angstroms
        lines = []
        for sym, real, xyz in zip(mol.symbols, mol.real, geom):
            label = sym if real else "@" + sym
            lines.append(f"{label:17}  {xyz[0]:>17.12f}  {xyz[1]:>17.12f}  {xyz[2]:>17.12f}")
        # Put energy in comment line
        comment = f"   {self.energy:14.10f}" if self.has_V else f"   {0.0}"
        return "\n".join([str(len(lines)), comment] + lines)

    def __len__(self) -> int:
        return len(self._mol.geometry.flatten())

    @property
    def x(self) -> np.ndarray:
        #return self.M @ self.mol.geometry.flatten()
        return self.mol.geometry.flatten()

    @property
    def mol(self) -> Molecule:
        return self._mol

    def update(self, newmol_geom:np.ndarray) -> None:
        # Modify the coordiantes of the bead molecule, clear all known values
        #   and set to the new "old" values
        # Probably shouldn't update beads if nothing has been done
        if not self.has_V or not self.has_grad or not self.has_hess:
            raise AttributeError("Energy, gradient, and/or Hessian has not been evaluated prior to bead update.")
        new_geom = self._own_geometry(newmol_geom) # Check the shape before changing anything
        # The mol setter makes a new molecule, so the current one needs no copy
        self._oldmol = self._mol
        self._oldV = self._V
        self._oldgrad = self._grad
        self._oldhess = self._hess
        self.mol = new_geom

    @mol.setter
    def mol(self, newmol_geom:np.ndarray) -> None:
        # Assigning a geometry (bohr, (natoms, 3) or flat) moves the bead and
        #   clears its energy, gradient, and Hessian
        self._mol = update_molecule(self._mol, geometry=self._own_geometry(newmol_geom))
        self.has_V = False
        self.has_grad = False
        self.has_hess = False

    @property
    def has_data(self) -> bool:
        return self.has_V or self.has_grad or self.has_hess

    @property
    def energy(self) -> float:
        if self.has_V:
            return self._V
        else:
            raise AttributeError("No energy for structure!")

    @energy.setter
    def energy(self, energy_fxn:Callable[[Molecule],float]) -> None:
        # Assigning a function evaluates it at this bead's geometry
        self.set_energy(energy_fxn(self.mol))

    def set_energy(self, V:float) -> None:
        # Store an energy that was already computed for this bead's geometry
        self._V = V
        self.has_V = True

    @property
    def gradient(self) -> np.ndarray:
        if self.has_grad:
            return self._grad
        else:
            raise AttributeError("No gradient for structure!")

    @gradient.setter
    def gradient(self, grad_fxn:Callable[[Molecule],np.ndarray]) -> None:
        # Assigning a function evaluates it at this bead's geometry
        self.set_gradient(grad_fxn(self.mol))

    def set_gradient(self, g:np.ndarray) -> None:
        # Store a gradient that was already computed for this bead's geometry
        g = np.asarray(g)
        if g.size != len(self):
            raise ValueError("Computed gradient length does not match Bead molecule.")
        # Electronic structure programs typically keep the gradient as an (N,3) array.
        #   We want it flat.
        self._grad = g.flatten()
        self.has_grad = True

    @property
    def hessian(self) -> np.ndarray:
        if self.has_hess:
            return self._hess
        else:
            raise AttributeError("No Hessian for structure!")

    @hessian.setter
    def hessian(self, hess_fxn:Callable[[Molecule],np.ndarray]) -> None:
        # Assigning a function evaluates it at this bead's geometry
        self.set_hessian(hess_fxn(self.mol))

    def set_hessian(self, h:np.ndarray) -> None:
        # Store a Hessian that was already computed for this bead's geometry
        h = np.asarray(h)
        if h.shape != (len(self), len(self)):
            raise ValueError("Computed Hessian length does not match Bead molecule.")
        self._hess = h
        self.has_hess = True

    # DFP positive definite
    #def update_hessian(self, mol):
    #    if self._oldhess is None:
    #        raise AttributeError("No Hessian has been previosly computed!")
    #    sk = (self.mol.geometry - self._oldmol.geometry).flatten()
    #    g = self.gradient
    #    gk = self._oldgrad
    #    l = len(self)
    #    yk = g - gk
    #    gamma = np.dot(yk, sk) ** -1
    #    syT = np.outer(sk, yk)
    #    Bkp1 = (np.eye(l) - gamma*syT.T) @ self._oldhess @ (np.eye(l) - gamma * syT) + gamma * np.outer(yk, yk)
    #    return Bkp1
    
    # Bofill as used in Optking
    def update_hessian(self, mol:Molecule) -> np.ndarray:
        """
            Hessian update scheme, using previous Hessian, old gradient, 
                and new gradient.
            Bofill_Hess = (1-phi) * MS_Hess + phi * Powell_Hess
        """
        if self._oldhess is None: # Consider using empirical Hess guess
            raise AttributeError("No Hessian has been previosly computed!")
        dq = (self.mol.geometry - self._oldmol.geometry).flatten()
        dg = self.gradient - self._oldgrad
        dqdq = dq @ dq
        H = self._oldhess

        Z = -1.0 * np.dot(H, dq) + dg
        qz = np.dot(dq, Z)
        zz = np.dot(Z, Z)

        phi = 1.0 - qz * qz / (dqdq * zz)
        if phi < 0.0:
            phi = 0.0
        elif phi > 1.0:
            phi = 1.0
        
        MS = np.outer(Z,Z) / qz
        Powell = (dq @ Z / dqdq**2) * np.outer(dq, dq)
        Powell += (1.0 / dqdq) * (np.outer(Z, dq) + np.outer(dq, Z))
        H_new = H + phi * Powell + (1.0 - phi) * MS
        return H_new

    def write(self, dir:pathlib.Path, idx:int, xyz:str|None=None) -> None:
        """
            Save bead and relevant attributes to files in dir:
                bead_<idx>.mol   XYZ (Angstrom) with the energy on the comment line
                bead_<idx>.json  the full molecule as QCSchema JSON: exact
                                 geometry, isotope masses, charge,
                                 multiplicity, which XYZ cannot hold
                bead_<idx>.grad, bead_<idx>.hess   if known
            xyz: this bead's str(), if the caller already has it (avoids
                formatting it twice when the same text also goes into
                all_structs.xyz).
        """
        dir = pathlib.Path(dir)
        root = f"bead_{idx}"
        with open(dir / f"{root}.mol", "w") as f:
            f.write(self.__str__() if xyz is None else xyz)
        with open(dir / f"{root}.json", "w") as f:
            f.write(self._mol.serialize("json"))
        if self.has_grad:
            _write_array_txt(dir / f"{root}.grad", self._grad)
        if self.has_hess:
            _write_array_txt(dir / f"{root}.hess", self._hess)

#    def _check_quantity(self, X):
#        # X is a vector or square matrix with shape 3N or 3Nx3N
#        if X.ndim == 1 or X.ndim == 2:
#            # Check shape
#            if np.array([i==3*self.natoms for i in X.shape]).all():
#                pass
#            else:
#                raise ValueError(f"Cannot mass weight quantity of shape {X.shape}")
#        else:
#            raise ValueError(f"Cannot mass weight quantity of shape {X.shape}")
#
#    def mass_weight_quantity(self, X):
#        self._check_quantity(X)
#        if X.ndim == 1:
#            return self.mW_M @ X
#        elif X.ndim == 2:
#            return self.mW_M @ X @ self.mW_M
#
#    def demass_weight_quantity(self, X):
#        self._check_quantity(X)
#        if X.ndim == 1:
#            return self.dmW_M @ X
#        elif X.ndim == 2:
#            return self.dmW_M @ X @ self.dmW_M


