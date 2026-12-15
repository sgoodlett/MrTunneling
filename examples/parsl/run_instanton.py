"""
    Instanton rate for CH4 + H -> CH3 + H2 (doublet) at UHF/STO-3G, the same
    system as examples/run.py, with the bead calculations spread over Parsl
    workers.

        Workstation, 4 workers:     python run_instanton.py local --workers 4
        Inside a Slurm job:         sbatch submit_slurm.sh
        Inside a PBS job:           qsub submit_pbs.sh
        From a Slurm login node:    python run_instanton.py slurm-pilot --nodes 2 --walltime 04:00:00
        Restart from a saved step:  python run_instanton.py local --workers 4 --restart instanton_run/step_12

    python run_instanton.py --help lists every option; README.md explains them.
"""
import argparse
import logging
import os
import pathlib
import re
import time
import parsl
import qcelemental as qcel
import mrtunneling
from mrtunneling import Instanton, ParslTaskDriver, proc_Hess
from mrtunneling.bead import Bead
from mrtunneling.constants import h2cm
from mrtunneling.fake_ring_polymer import FakeRingPolymer
from mrtunneling.partition_functions import kappa, rate

import configs
from psi4_driver import PsiRunner

HERE = pathlib.Path(__file__).resolve().parent

# Optimized reactant (CH4 + H) and transition state, UHF/STO-3G, Angstrom
REACTANT = """
0 2
C     0.185600783674     -0.015759262400     -0.204237642191
H     0.723949795324     -0.952705000257     -0.131943770269
H     0.883125099967      0.808645466307     -0.122182050146
H    -0.541471531280      0.045513716589      0.596089147682
H    -0.323201879001      0.035507345366     -1.158913019022
H    -2.952318219425      0.250681309539      3.248772307704
"""
TRANSITION_STATE = """
0 2
C     0.103078193976     -0.009035771321     -0.113423145025
H     0.608251306929     -0.959486718791      0.006807658474
H     0.775003550476      0.831178743166      0.011418788290
H    -0.771449723528      0.069805506653      0.848391957082
H    -0.453362774775      0.045146679726     -1.041040456325
H    -1.385776755607      0.120943170367      1.524932008844
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", choices=["local", "slurm-allocation", "pbs-allocation", "slurm-pilot"],
                   help="where the workers run (see configs.py)")
    p.add_argument("--cores-per-worker", type=int, default=1,
                   help="cores (Psi4 threads) for each bead calculation (default 1)")
    p.add_argument("--workers", type=int, default=4,
                   help="local only: number of worker processes (default 4)")
    p.add_argument("--nodes", type=int, default=1,
                   help="slurm-pilot only: nodes in the pilot job (default 1)")
    p.add_argument("--walltime", default="01:00:00",
                   help="slurm-pilot only: walltime of the pilot job (default 01:00:00)")
    p.add_argument("--temperature", type=float, default=400.0, help="K (default 400)")
    p.add_argument("--nbeads", type=int, default=16,
                   help="beads in half of the ring polymer (default 16)")
    p.add_argument("--max-iter", type=int, default=50, help="optimization steps (default 50)")
    p.add_argument("--restart", type=pathlib.Path, default=None,
                   help="continue from a directory saved by an earlier run, e.g. instanton_run/step_12")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("instanton_run"),
                   help="directory for optimization steps (default instanton_run)")
    return p.parse_args()


def worker_pythonpath() -> str:
    """
        Directories the workers need on PYTHONPATH: this one, for psi4_driver,
        and the one holding the mrtunneling package used here, unless it is an
        installed package. Workers then import the same code as this script.
    """
    paths = [str(HERE)]
    pkg_parent = pathlib.Path(mrtunneling.__file__).resolve().parents[1]
    if pkg_parent.name not in ("site-packages", "dist-packages"):
        paths.append(str(pkg_parent))
    return os.pathsep.join(paths)


def make_config(args:argparse.Namespace) -> parsl.Config:
    # Runs before the workers start on every node (pilot) or once before they
    #   are launched (local and allocation, where they inherit it)
    worker_init = f'export PYTHONPATH="{worker_pythonpath()}${{PYTHONPATH:+:$PYTHONPATH}}"'
    run_dir = str(args.out / "runinfo")
    if args.config == "local":
        return configs.local(args.workers, args.cores_per_worker, run_dir, worker_init)
    if args.config == "slurm-allocation":
        return configs.slurm_allocation(args.cores_per_worker, run_dir, worker_init)
    if args.config == "pbs-allocation":
        return configs.pbs_allocation(args.cores_per_worker, run_dir, worker_init)
    return configs.slurm_pilot(args.cores_per_worker, args.nodes, args.walltime,
                               run_dir, worker_init)


def bead_with(mol:qcel.models.Molecule, result:dict) -> Bead:
    # A Bead holding an energy, gradient, and exact Hessian computed elsewhere
    bead = Bead(mol)
    bead.set_energy(result["energy"])
    bead.set_gradient(result["gradient"])
    bead.set_hessian(result["hessian"])
    bead.exact_hessian = True
    return bead


def main() -> None:
    args = parse_args()
    opt_plan = {
        "step_limit": 0.05,
        "max_iter": args.max_iter,
        "grad_rms_convergence": 1e-6,
        "grad_max_convergence": 1e-6,
        "step_rms_convergence": 1e-6,
        "step_max_convergence": 1e-6,
        "hess_every": 0,
        "opt_method": "evf",
    }
    r_mol = qcel.models.Molecule.from_data(REACTANT)
    ts_mol = qcel.models.Molecule.from_data(TRANSITION_STATE)
    start = time.perf_counter()

    # Parsl logs in detail to <out>/runinfo/*/parsl.log. Keep that out of the
    #   terminal: qcelemental's Molecule.align, used when the instanton aligns
    #   its beads, attaches a stderr handler to the root logger, and Parsl's
    #   logger would pass every record up to it.
    logging.getLogger("parsl").propagate = False

    # Leaving the with-block shuts down the workers (and any pilot jobs),
    #   even if the optimization raises
    with parsl.load(make_config(args)):
        # The wrapped driver is copied to each worker. Its thread count comes
        #   from OMP_NUM_THREADS, which the executor sets to cores_per_worker.
        driver = ParslTaskDriver(PsiRunner(method="scf",
                                           options={"reference": "uhf", "basis": "sto-3g"},
                                           memory="500 MB"))

        # Reactant and transition state: two independent jobs, so send them
        #   together and they run at the same time
        everything = {"energy": True, "gradient": True, "hessian": True}
        r_result, ts_result = driver.map_compute([(r_mol, everything), (ts_mol, everything)])
        r_bead, ts_bead = bead_with(r_mol, r_result), bead_with(ts_mol, ts_result)
        freqs, _ = proc_Hess(ts_mol, ts_bead.hessian)
        print(f"Transition state imaginary frequency: {freqs[0]*h2cm:.1f} cm-1")

        if args.restart is None:
            inst = Instanton.initiate_from_TS(args.temperature, ts_mol, ts_bead.hessian,
                                              args.nbeads, driver, delta=0.1)
        else:
            m = re.fullmatch(r"step_(\d+)", args.restart.name)
            inst = Instanton.restart(str(args.restart), driver, temp=args.temperature,
                                     restart_at=int(m.group(1)) if m else 0)
        print(f"Crossover temperature: {inst.crossover_T():.1f} K")

        # Every bead evaluation in here is one Parsl task per bead
        inst.optimize(opt_plan, save_dir_prefix=f"{args.out}/")

        # Exact Hessians at the converged instanton, for the rate
        inst.evaluate_all_beads(der_lvl=2)
        inst.save_state(str(args.out / "converged_exact_hess"))

    # The rate needs no more electronic structure calculations
    r_rp = FakeRingPolymer(inst, r_bead)
    ts_rp = FakeRingPolymer(inst, ts_bead)
    print(f"Rate:  {rate(inst, r_rp)}")
    print(f"kappa: {kappa(inst, ts_rp)}")
    print(f"Wall time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
