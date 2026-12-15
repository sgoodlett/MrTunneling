"""
    Parsl configurations for run_instanton.py. Pick the one that matches
    where the run script runs, and edit the values marked EDIT for your site.

        local             one machine: a workstation or an interactive node
        slurm_allocation  inside a Slurm batch job; workers on every node of
                          the job (recommended for clusters; see submit_slurm.sh)
        pbs_allocation    inside a PBS batch job (see submit_pbs.sh)
        slurm_pilot       on a login node; Parsl submits Slurm jobs that
                          start the workers

    All of them use Parsl's HighThroughputExecutor (HTEX): each node runs a
    pool of worker processes, and each worker runs one bead calculation at a
    time on cores_per_worker cores. The number of workers on a node is
    (cores on the node) // cores_per_worker.

    cpu_affinity="block" pins every worker to its own set of cores and sets
    OMP_NUM_THREADS to cores_per_worker in that worker, which PsiRunner uses
    for its thread count.

    retries=1: a task that fails is run once more. This mostly helps when a
    worker is lost (a node fails, or a pilot job hits its walltime); a
    calculation that fails on its own will usually fail again.
"""
import os
from parsl.config import Config
from parsl.executors import HighThroughputExecutor
from parsl.launchers import MpiExecLauncher, SrunLauncher
from parsl.providers import LocalProvider, SlurmProvider


def _executor(provider, cores_per_worker:int, **kwargs) -> HighThroughputExecutor:
    return HighThroughputExecutor(
        label="beads",
        cores_per_worker=cores_per_worker,
        cpu_affinity="block",
        provider=provider,
        **kwargs)


def local(workers:int, cores_per_worker:int=1, run_dir:str="runinfo",
          worker_init:str="") -> Config:
    """
        workers worker processes on this machine, each using cores_per_worker
        cores. Keep workers * cores_per_worker <= the number of cores.
    """
    provider = LocalProvider(init_blocks=1, min_blocks=1, max_blocks=1,
                             worker_init=worker_init)
    return Config(
        executors=[_executor(provider, cores_per_worker,
                             max_workers_per_node=workers,
                             address="127.0.0.1")],   # everything is on this machine
        retries=1,
        run_dir=run_dir)


def slurm_allocation(cores_per_worker:int, run_dir:str="runinfo",
                     worker_init:str="") -> Config:
    """
        For a run script started by sbatch. srun starts one worker pool on
        each node of the job. The workers inherit the job's environment
        (modules, conda environment, PYTHONPATH), so worker_init is usually
        empty.
    """
    nodes = int(os.environ["SLURM_JOB_NUM_NODES"])
    cpus = int(os.environ["SLURM_CPUS_ON_NODE"])
    # One worker pool per node, given every CPU on the node. srun does not
    #   pass --cpus-per-task on from sbatch (Slurm >= 22.05), and without it
    #   each pool would be confined to one CPU. --cpu-bind=none leaves the
    #   pinning to Parsl's cpu_affinity.
    launcher = SrunLauncher(overrides=f"--nodes={nodes} --ntasks-per-node=1 "
                                      f"--cpus-per-task={cpus} --cpu-bind=none")
    provider = LocalProvider(nodes_per_block=nodes, init_blocks=1, min_blocks=1,
                             max_blocks=1, launcher=launcher, worker_init=worker_init)
    return Config(executors=[_executor(provider, cores_per_worker)],
                  retries=1, run_dir=run_dir)


def pbs_allocation(cores_per_worker:int, run_dir:str="runinfo",
                   worker_init:str="") -> Config:
    """
        For a run script started by qsub. mpiexec starts one worker pool on
        each node listed in $PBS_NODEFILE.
    """
    with open(os.environ["PBS_NODEFILE"]) as f:
        nodes = len({line.strip() for line in f if line.strip()})
    # EDIT: the flags below are for Cray PALS mpiexec (e.g. ALCF Polaris),
    #   which passes the job's environment to every node. For Open MPI, which
    #   does not, use
    #   MpiExecLauncher(bind_cmd="--bind-to",
    #                   overrides="--map-by ppr:1:node -x PATH -x PYTHONPATH -x PSI_SCRATCH")
    launcher = MpiExecLauncher(bind_cmd="--cpu-bind", overrides="--ppn 1")
    provider = LocalProvider(nodes_per_block=nodes, init_blocks=1, min_blocks=1,
                             max_blocks=1, launcher=launcher, worker_init=worker_init)
    return Config(executors=[_executor(provider, cores_per_worker)],
                  retries=1, run_dir=run_dir)


def slurm_pilot(cores_per_worker:int, nodes:int, walltime:str,
                run_dir:str="runinfo", worker_init:str="") -> Config:
    """
        For a run script on a login node. Parsl submits one Slurm job
        ("block") of `nodes` nodes and keeps exactly one alive while the
        script runs, starting a new one if it ends.
        The job starts with a fresh environment, so worker_init has to load
        modules and activate the Python environment.
        walltime: "HH:MM:SS"; long enough for the whole optimization.
    """
    cores_per_node = 128                         # EDIT: cores on one compute node
    site_setup = "\n".join([
        "module load anaconda",                  # EDIT: your modules
        "conda activate psi4_env",               # EDIT: your environment
        "export PSI_SCRATCH=${TMPDIR:-/tmp}",     # node-local scratch for Psi4
    ])
    launcher = SrunLauncher(overrides=f"--ntasks-per-node=1 --cpus-per-task={cores_per_node} "
                                      "--cpu-bind=none")
    provider = SlurmProvider(
        partition="compute",                     # EDIT
        account="my_allocation",                 # EDIT
        qos=None,                                # EDIT if your site needs one
        nodes_per_block=nodes,
        cores_per_node=cores_per_node,
        init_blocks=1, min_blocks=1, max_blocks=1,
        walltime=walltime,
        exclusive=True,
        launcher=launcher,
        worker_init=site_setup + "\n" + worker_init,
        scheduler_options="",                    # EDIT: extra "#SBATCH ..." lines
    )
    return Config(executors=[_executor(provider, cores_per_worker)],
                  retries=1, run_dir=run_dir)
