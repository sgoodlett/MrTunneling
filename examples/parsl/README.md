# Running bead calculations in parallel with Parsl

`mrtunneling.ParslTaskDriver` runs the electronic structure calculations for
the beads of a ring polymer in parallel, on one machine or across the nodes of
a cluster, using [Parsl](https://parsl-project.org). It wraps any existing
`TaskDriver`, and the instanton code does not change: `Instanton.optimize`,
`evaluate_all_beads`, and the rate functions work the same as with a serial
driver. Each bead gets exactly the calculation it would get serially, so a
deterministic driver gives bit-for-bit the same results; a multithreaded
program like Psi4 varies in the last digits from run to run either way.

This directory has a complete example: the instanton rate for
CH<sub>4</sub> + H → CH<sub>3</sub> + H<sub>2</sub> at UHF/STO-3G (the same
system as `examples/run.py`), with Parsl configurations for a workstation,
Slurm, and PBS.

| File | What it is |
|---|---|
| `run_instanton.py` | The run script: reactant and TS calculations, instanton optimization, rate. |
| `psi4_driver.py` | A Psi4 `TaskDriver` written to run on Parsl workers. |
| `configs.py` | Parsl configurations: `local`, `slurm_allocation`, `pbs_allocation`, `slurm_pilot`. |
| `submit_slurm.sh`, `submit_pbs.sh` | Batch scripts that run `run_instanton.py` inside one job. |

## Contents

1. [How it works](#how-it-works)
2. [Installation](#installation)
3. [Quick start on a workstation](#quick-start-on-a-workstation)
4. [Using ParslTaskDriver in your own script](#using-parsltaskdriver-in-your-own-script)
5. [Writing a driver for Parsl](#writing-a-driver-for-parsl)
6. [Choosing workers and cores](#choosing-workers-and-cores)
7. [Running on a cluster](#running-on-a-cluster)
8. [Failures and restarts](#failures-and-restarts)
9. [Logs](#logs)
10. [Troubleshooting](#troubleshooting)
11. [When Parsl is not worth it](#when-parsl-is-not-worth-it)
12. [API summary](#api-summary)

## How it works

Every optimization step evaluates all N/2 beads of the half ring polymer,
then takes a step using all of their energies, gradients, and Hessians. The
beads don't depend on each other, so they can all be computed at once; the
step itself is cheap linear algebra.

`RingPolymer.evaluate_all_beads` collects the beads that still need
something computed and hands them all to the task driver in one call,
`task_driver.map_compute(jobs)`. A plain `TaskDriver` runs the jobs one after
another. `ParslTaskDriver` submits each bead as a Parsl task, waits for all of
them, and returns the results in bead order:

```
 run script (one process)                       workers (many processes, any nodes)
 ─────────────────────────                      ───────────────────────────────────
 optimize():
   evaluate_all_beads()  ── bead 0  ──────────▶  setup_env(); compute(mol)   ┐
                         ── bead 1  ──────────▶  setup_env(); compute(mol)   │ at the
                         ── ...                  ...                         │ same time
                         ── bead 15 ──────────▶  setup_env(); compute(mol)   ┘
                         ◀── results, in bead order, when all have finished
   take step (local linear algebra)
   evaluate_all_beads()  ── ...
```

Parsl's `HighThroughputExecutor` runs a *worker pool* on each node it is
given. A pool runs one worker process per `cores_per_worker` cores, and each
worker runs one bead calculation at a time. The pools are started once and
stay up for the whole run, so a bead never waits in the batch queue; only the
pools do, once, when they start.

Each task sends a pickled copy of your driver and the bead's molecule to a
worker. The worker calls `driver.setup_env()` and then
`driver.compute(mol, energy=..., gradient=..., hessian=...)`, and sends back a
dict of numpy arrays. The run script keeps the progress bar and all the
optimizer state.

## Installation

Install Parsl in the environment you run MrTunneling from:

```bash
pip install parsl           # or, from the repository root: pip install -e ".[parsl]"
```

Parsl is only needed when a `ParslTaskDriver` submits its first task;
MrTunneling imports without it.

**The workers must be able to import `mrtunneling`, Psi4, and your driver
module.** They start in fresh processes, often on other nodes, and do not
see the directory you launched from. Check from a directory outside the
repository:

```bash
cd /tmp && python -c "import mrtunneling, psi4, parsl"
```

If `mrtunneling` is not found, install it from the repository root with
`pip install -e .`. `run_instanton.py` also puts its own directory (for
`psi4_driver.py`) and the directory holding the `mrtunneling` it imported on
the workers' `PYTHONPATH`, so the example runs even from a source checkout.

## Quick start on a workstation

```bash
cd examples/parsl
python run_instanton.py local --workers 4 --cores-per-worker 2
```

This starts 4 worker processes with 2 Psi4 threads each (8 cores), computes
the reactant and transition state, optimizes a 16-bead (half ring) instanton
at 400 K, and prints the rate and tunneling factor. Optimization steps are
saved in `instanton_run/step_*`, and Parsl's logs in `instanton_run/runinfo/`.

`python run_instanton.py --help` lists the options: temperature, number of
beads, maximum steps, output directory, and restart.

For reference, on an 8-core workstation this run (17 optimization steps,
306 calculations) took 68 s. The same workflow with the serial `PsiRunner`
using all 8 cores as Psi4 threads took 219 s. The rate agreed to 4 parts in
10<sup>5</sup> and κ to 1 part in 10<sup>6</sup>, about the same spread as
between two runs of the same configuration.

## Using ParslTaskDriver in your own script

Three changes to a serial script:

```python
import logging
import parsl
from mrtunneling import Instanton, ParslTaskDriver
from configs import local                      # or your own parsl.Config
from psi4_driver import PsiRunner              # your driver, from a module

logging.getLogger("parsl").propagate = False   # Parsl's log stays in parsl.log (see below)
with parsl.load(local(workers=4, cores_per_worker=2)):   # 1. start Parsl
    driver = ParslTaskDriver(PsiRunner())                # 2. wrap the driver
    inst = Instanton.initiate_from_TS(400.0, ts_mol, ts_hess, 16, driver)
    inst.optimize(opt_plan)                              #    unchanged
    inst.evaluate_all_beads(der_lvl=2)                   #    unchanged
                                                         # 3. leaving the block stops the workers
k = kappa(inst, ts_rp)       # no more calculations, so this can be outside the block
```

- `parsl.load(config)` must come before the first calculation. Used as a
  context manager, it shuts the workers down (and cancels any pilot jobs)
  when the block ends, including when an exception is raised.
- Without the `propagate = False` line, Parsl's DEBUG log fills the terminal
  once the instanton is created. Aligning the beads calls qcelemental's
  `Molecule.align`, which logs through the root logger and so gives it a
  stderr handler; Parsl's logger passes all its records up to that handler.
- Single calculations also run on the workers: `driver.energy(mol)`,
  `driver.gradient(mol)`, `driver.hessian(mol)`, and
  `driver.compute(mol, energy=True, gradient=True, hessian=True)`.
- Independent calculations outside the instanton can be sent together with
  `map_compute`, so they run at the same time. `run_instanton.py` does this
  for the reactant and transition state:

  ```python
  everything = {"energy": True, "gradient": True, "hessian": True}
  r_result, ts_result = driver.map_compute([(r_mol, everything), (ts_mol, everything)])
  r_bead = Bead(r_mol)
  r_bead.set_energy(r_result["energy"])
  r_bead.set_gradient(r_result["gradient"])
  r_bead.set_hessian(r_result["hessian"])
  r_bead.exact_hessian = True
  ```

- `Instanton.restart(step_dir, driver, ...)` works the same with a
  `ParslTaskDriver`.

## Writing a driver for Parsl

`ParslTaskDriver` sends a pickled copy of your driver to the worker with
every task, so a driver has to meet three conditions. `psi4_driver.py` meets
all of them.

**1. Define the class in a module the workers can import, not in the run
script.** Pickle stores a class by name. A class defined in the script you
run lives in `__main__`, and on a worker `__main__` is Parsl's worker
program, so unpickling fails with
`Can't get attribute 'PsiRunner' on <module '__main__'>`. Put the driver in
its own file (like `psi4_driver.py`), import it in the run script, and make
sure the file's directory is on the workers' `PYTHONPATH`.

**2. Hold only picklable attributes.** Strings, numbers, lists, dicts, and
numpy arrays are fine. Program objects (Psi4 wavefunctions, open files,
compiled Fortran functions from f2py, loaded ML models) usually are not, and
should be created in `setup_env` instead. If you need to keep one on the
instance, drop it when pickling:

```python
class MyPESDriver(TaskDriver):
    def __init__(self):
        super().__init__()
        self._pes = None
        self.setup_env()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pes"] = None          # rebuilt on the worker
        return state

    def setup_env(self):
        if self._pes is None:
            import importlib
            self._pes = importlib.import_module("chempotpy.CH5.CH5_VBMM_CBG_2009").pes
```

**3. Do process-wide setup in `setup_env`.** Program options, thread counts,
memory, and scratch locations are set per process. Setting them in
`__init__` only sets them in the process that made the driver. The worker
calls `setup_env()` before every task, so it must be safe to call
repeatedly and should be cheap. Call it from `__init__` too if the driver
also runs without Parsl. `PsiRunner.setup_env` resets Psi4's options and sets
them again, so nothing left over from an earlier task carries into the next.

**Optional: override `compute` to share work.** `compute` is asked for any
combination of energy, gradient, and Hessian for one molecule. The default
calls `energy`, `gradient`, and `hessian` separately. Most programs get the
energy from a gradient calculation for free; `PsiRunner.compute` takes it
from the gradient's wavefunction, which saves one SCF per bead on every
gradient-only step. Return a dict with a key for each requested quantity.

**Return derivatives in the molecule's own frame.** This applies to every
driver, with or without Parsl. Many programs move a molecule to its center
of mass and reorient it, and some then return the gradient and Hessian in
that new frame. Psi4 does this whenever it finds symmetry. Molecules from
beads have `fix_com` and `fix_orientation` set to ask for the input frame,
so pass them on. For molecules from elsewhere, such as a transition state you
compute directly, `mrtunneling.utils.fix_frame(mol)` sets them. `PsiRunner`
sends `fix_frame(mol).to_string(dtype="psi4")`, which includes `no_com` and
`no_reorient`.

**Thread safety.** With Parsl's `HighThroughputExecutor`, each worker is a
separate process. Parsl's `ThreadPoolExecutor` shares one driver object
across threads in one process; Psi4 and most Fortran codes are not
thread-safe, so use it only for testing with thread-safe model potentials.

## Choosing workers and cores

The settings that matter:

| Setting | Where | Meaning |
|---|---|---|
| `cores_per_worker` | `--cores-per-worker`, `configs.py` | cores for each bead calculation; becomes `OMP_NUM_THREADS` and Psi4's thread count |
| workers per node | cores on node ÷ `cores_per_worker` (`--workers` locally) | bead calculations running at once on one node |
| nodes | batch script or `--nodes` | |
| N/2 | `--nbeads` | bead calculations per optimization step |

Guidelines:

- **Total workers = N/2 is the ideal.** Every bead then runs at once and a
  step takes as long as the slowest bead. Workers beyond N/2 sit idle.
- **With fewer workers than N/2, choose a divisor of N/2.** 16 beads on 8
  workers take two rounds; on 10 workers they still take two rounds, and 4
  workers sit idle in the second.
- **Prefer more workers with fewer cores each, up to N/2.** Quantum chemistry
  codes rarely scale linearly with threads, while separate beads scale
  perfectly. Once there is a worker for every bead, put spare cores into
  `cores_per_worker` instead.
- **Memory:** each worker runs its own calculation, so (Psi4 `memory`) ×
  (workers per node) must fit in a node's memory, with some room to spare.
  `HighThroughputExecutor(mem_per_worker=...)` (in GB) caps the number of
  workers per node by memory.
- **Hessian steps are much slower than gradient steps.** With
  `hess_every: 0` only the first step (and the final exact-Hessian
  evaluation) needs Hessians. Size the run for the gradient steps, which are
  the bulk of it, unless Hessians are frequent.
- Bead doubling (`double_beads`) changes N/2 partway through a calculation;
  the worker count doesn't need to change, but the guidelines above apply to
  the new N/2.

Example: 16 half-ring beads on two 64-core nodes with `cores_per_worker=4`
gives 32 workers, so every bead runs at once with 16 workers to spare. Using
`cores_per_worker=8` instead gives 16 workers, still one per bead, with twice
the threads each. That is the better choice here.

## Running on a cluster

There are two ways to get workers onto compute nodes. **Running everything
inside one batch job is simpler and recommended.**

### Inside one batch job (recommended)

Submit a batch job that runs the run script. Parsl starts worker pools on all
the nodes of that job and keeps them for the whole run.

**Slurm:** edit the `#SBATCH` lines, modules, and environment in
`submit_slurm.sh`, then

```bash
cd examples/parsl
sbatch submit_slurm.sh
```

`configs.slurm_allocation` reads the node count and cores per node from the
job (`SLURM_JOB_NUM_NODES`, `SLURM_CPUS_ON_NODE`) and starts one worker pool
per node with `srun`. It passes `--cpus-per-task` to `srun` explicitly:
since Slurm 22.05, `srun` does not inherit it from `sbatch`, and without it
every worker on a node would share one core. `--cpu-bind=none` leaves the
core pinning to Parsl (`cpu_affinity="block"`).

**PBS:** edit `submit_pbs.sh`, then `qsub submit_pbs.sh`.
`configs.pbs_allocation` counts the nodes in `$PBS_NODEFILE` and starts one
worker pool per node with `mpiexec`. The `mpiexec` flags differ between MPI
implementations; the defaults are for Cray PALS (e.g. ALCF Polaris), and the
comment in `configs.py` gives the Open MPI equivalent.

In both, the run script runs on the first node and spends almost all of its
time waiting, so it can share that node with a worker pool. The workers
inherit the job's environment (modules, conda environment, `PYTHONPATH`,
`PSI_SCRATCH`).

Set the walltime for the whole calculation: reactant and TS, the
optimization, and the final exact Hessians. If the job runs out, restart
from the last saved step (see [Failures and restarts](#failures-and-restarts)).

### Pilot jobs from a login node

Here the run script runs on a login node, and Parsl submits Slurm jobs
("blocks") that start the worker pools:

```bash
python run_instanton.py slurm-pilot --nodes 2 --walltime 04:00:00 --cores-per-worker 8
```

Edit `configs.slurm_pilot` first: partition, account, cores per node, and
the `worker_init` lines that load modules and activate your environment.
The pilot job starts with a fresh environment, unlike the workers in the
allocation mode.

Use this only when you have a reason to. For example, a short queue limit
may mean a new pilot job should be started when one ends (`min_blocks=1`
does this automatically, and `retries=1` reruns the tasks that were lost),
or a site may prefer you not to hold nodes while you wait. The run script
must keep running on the login node for the whole calculation, so use
`tmux`/`screen` or `nohup`, and check that your site allows long-running
processes there. For PBS, swap `SlurmProvider` for `PBSProProvider` and
`SrunLauncher` for `MpiExecLauncher`.

The workers connect back to the run script over the network. If the pilot
job starts but no task ever runs, the compute nodes probably can't reach the
login node's default address; see [Troubleshooting](#troubleshooting).

### Scratch space

Psi4 writes scratch files per process. Point `PSI_SCRATCH` at node-local
storage (`$TMPDIR` or `/tmp` on most clusters), not your home or project
directory; the batch scripts do this. `PsiRunner` calls `psi4.core.clean()`
after every calculation so long-lived workers don't accumulate files.

## Failures and restarts

**A failing calculation.** If a bead's task raises (an SCF that doesn't
converge, for example), Parsl runs it once more (`retries=1` in `configs.py`).
If it fails again, `map_compute` waits for the other beads to finish, then
raises

```
RuntimeError: 1 of 16 Parsl tasks failed. First failure, job 7: ...
```

with the original exception attached as the cause. No bead is updated by the
failed evaluation, so the ring polymer is left as it was before that step.

**A lost worker or node.** Tasks running on a worker that dies are failed by
Parsl and retried on the remaining or replacement workers.

**Restarting.** `optimize` saves the instanton in `<out>/step_<n>` every
`save_every` steps and at the last step. Continue with

```bash
python run_instanton.py local --workers 4 --restart instanton_run/step_12
```

`run_instanton.py` numbers the new steps after the step it restarts from.
Exact Hessians are recomputed at the first step of a restart.

Each saved step holds `bead_<i>.json`, the bead's full molecule (exact
geometry, isotope masses, charge, multiplicity), and `read_state` uses it.
Directories saved by earlier versions only have the XYZ in `bead_<i>.mol`.
`read_state` still reads those, but it warns, because isotope masses, charge,
and multiplicity then take their default values.

## Logs

Parsl writes its logs to `run_dir`, which `run_instanton.py` sets to
`<out>/runinfo/`. Each run gets a numbered directory:

```
instanton_run/runinfo/000/
    parsl.log                     the run script's Parsl log: task submission and completion
    submit_scripts/               the scripts that start the worker pools, and their output:
                                  *.out/*.err (local, allocation), *.stdout/*.stderr (pilot jobs)
    beads/                        executor logs ("beads" is the executor label in configs.py)
        interchange.log
        block-0/<manager-id>/     one directory per worker pool
            manager.log
            worker_<n>.log        one per worker
```

When something goes wrong on the workers, look at the error output in
`submit_scripts/` (`*.err`, or `*.stderr` for pilot jobs) first (the pools failed to start), then the worker logs.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'mrtunneling'` (or `psi4_driver`) from a task | The workers can't import it. Install MrTunneling with `pip install -e .`, and put your driver's directory on `PYTHONPATH` in `worker_init` (`run_instanton.py` does both). |
| `AttributeError: Can't get attribute 'MyDriver' on <module '__main__'>` | The driver class is defined in the run script. Move it to its own module. |
| `TypeError: cannot pickle '...' object` | The driver holds something that can't be pickled. Create it in `setup_env` and drop it in `__getstate__` (see [Writing a driver for Parsl](#writing-a-driver-for-parsl)). |
| `NoDataFlowKernelError` / `Must first load config` | `parsl.load(config)` wasn't called, or the calculation ran after its `with` block ended. |
| Progress stays at 0% and nothing happens | The worker pools never started or can't reach the run script. Check the error output in `runinfo/<n>/submit_scripts/` (`*.err`, or `*.stderr` for pilot jobs). If the pools start but never connect, set `address` on the executor to an interface the compute nodes can reach, e.g. `from parsl.addresses import address_by_interface` and `address=address_by_interface("ib0")`. |
| `FileNotFoundError: ... 'interchange.py'` or `process_worker_pool.py: command not found` | Parsl's commands aren't on `PATH`: the Python environment isn't activated. Activate it in the batch script (or `worker_init` for pilot jobs). |
| Calculations are far slower than when run alone; load is much higher than the core count | Oversubscribed cores. Make sure `workers × cores_per_worker` ≤ cores, that the driver uses `OMP_NUM_THREADS` (or `cores_per_worker`) threads, and on Slurm that `srun` gets `--cpus-per-task` (see above). |
| Workers killed or Psi4 memory errors | Too many workers for the node's memory. Lower Psi4's `memory`, raise `cores_per_worker`, or set `mem_per_worker`. |
| Lines like `DEBUG:parsl.dataflow.dflow:Task 2 will be sent to executor beads` fill the terminal | Parsl's log is reaching a root-logger handler. Add `logging.getLogger("parsl").propagate = False` to the run script (see [Using ParslTaskDriver in your own script](#using-parsltaskdriver-in-your-own-script)). |
| A run directory such as `runinfo/` appears where you launched | That is Parsl's default `run_dir`; pass `run_dir=` in the `Config`. |

## When Parsl is not worth it

Each Parsl task costs a few milliseconds of overhead: pickling, network
messages, and the `setup_env` call. That is nothing next to an ab initio
gradient, but it is far more than evaluating an analytic potential energy
surface (e.g. the chempotpy surfaces, which take microseconds per call). For
those, the serial driver is faster; just don't wrap it.

## API summary

**`ParslTaskDriver(driver, executors="all")`** (in `mrtunneling`)

- `driver`: the `TaskDriver` that does the calculations. Copied to the
  worker with each task, so changes made to it on a worker don't come back.
- `executors`: the label (or list of labels) of the executors in the Parsl
  config to run on; `"all"` lets Parsl choose.
- `map_compute(jobs, callback=None)`: submit every `(mol, request)` in
  `jobs`, wait for all of them, and return the result dicts in the same
  order. `callback(n_done)` is called as tasks finish.
- `compute`, `energy`, `gradient`, `hessian`: single calculations, also run
  as Parsl tasks.

**`TaskDriver`** hooks, which all drivers have:

- `setup_env()`: process-wide setup. No-op by default.
- `compute(mol, energy=True, gradient=False, hessian=False) -> dict`: the
  requested quantities, keyed `"energy"`, `"gradient"`, `"hessian"`.
- `map_compute(jobs, callback=None) -> list[dict]`: run many `compute` calls;
  serial by default.

**`Bead.set_energy(V)`, `set_gradient(g)`, `set_hessian(H)`**: store values
computed elsewhere, with the same shape checks as assigning a function to
`bead.energy`, `bead.gradient`, or `bead.hessian`.
