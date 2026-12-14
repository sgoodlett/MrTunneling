import qcelemental as qcel
import psi4
from mrtunneling import TaskDriver
from mrtunneling.utils import fix_frame

class PsiRunner(TaskDriver):
    def __init__(self):
        super().__init__()
        psi4.set_memory('500 MB')
        #psi4.set_output_file('output.dat', False)
        psi4.core.be_quiet()
        psi4.set_options({'reference': 'uhf', "basis": "sto-3g"})
        self.method = "scf"

    # fix_frame adds no_com and no_reorient to the Psi4 input. Without them,
    #   Psi4 reorients a molecule it finds symmetric and returns the gradient
    #   and Hessian in its reoriented frame instead of the molecule's.

    def energy(self, mol):
        psi4.geometry(fix_frame(mol).to_string(dtype="psi4"))
        return psi4.energy(self.method)

    def gradient(self, mol):
        psi4.geometry(fix_frame(mol).to_string(dtype="psi4"))
        G, wfn = psi4.gradient(self.method, return_wfn=True)
        return G.np

    def hessian(self, mol):
        psi4.geometry(fix_frame(mol).to_string(dtype="psi4"))
        H, wfn = psi4.hessian(self.method, return_wfn=True)
        return H.np


