"""
    Parallel bead calculations with Parsl (https://parsl-project.org).

    ParslTaskDriver wraps any TaskDriver. Every evaluation of a ring polymer
    becomes one Parsl task per bead, so all the beads of an optimization step
    run at once on whatever the loaded Parsl configuration provides: local
    cores, the nodes of a batch job, or pilot jobs that Parsl submits to a
    scheduler such as Slurm or PBS.

        import parsl
        from mrtunneling import Instanton, ParslTaskDriver

        with parsl.load(config):
            driver = ParslTaskDriver(MyDriver())
            inst = Instanton.initiate_from_TS(T, ts_mol, ts_hess, 16, driver)
            inst.optimize(opt_plan)

    Parsl is optional and imported only when the first task is submitted:
    pip install parsl. examples/parsl/README.md has a full walkthrough with
    configurations for workstations and Slurm/PBS clusters.

    Requirements for the wrapped driver, which is pickled and sent to workers:
      - Its class is defined in a module the workers can import, not in the
        script being run (__main__).
      - Every attribute it holds can be pickled. Rebuild anything that can't
        (compiled functions, open files) in setup_env.
      - Process-wide setup (program options, threads, memory) is done in
        setup_env, which runs on the worker before every task.
"""
from collections.abc import Callable, Sequence
from concurrent.futures import as_completed
import numpy as np
from qcelemental.models.molecule import Molecule
from .task_driver import TaskDriver


def _run_on_worker(driver:TaskDriver, mol:Molecule, request:dict) -> dict:
    """
        The body of each Parsl task: prepare the worker process, then compute.
        Defined at module level so Parsl sends it by reference; mrtunneling
        must be importable on the workers.
    """
    driver.setup_env()
    return driver.compute(mol, **request)


class ParslTaskDriver(TaskDriver):
    def __init__(self, driver:TaskDriver, executors:list[str]|str="all") -> None:
        """
            driver: the TaskDriver that does the calculations. A copy of it
                is sent to the worker with each task.
            executors: label(s) of the Parsl executors to run on. The
                default, "all", lets Parsl use any executor in the config.

            parsl.load(config) must be called before the first calculation.
        """
        super().__init__()
        if isinstance(driver, ParslTaskDriver):
            raise TypeError("The driver is already a ParslTaskDriver.")
        if not isinstance(driver, TaskDriver):
            raise TypeError(f"Expected a TaskDriver, got {type(driver).__name__}.")
        self.driver = driver
        self.executors = executors
        self._app = None

    def __getstate__(self) -> dict:
        # The Parsl app is rebuilt on demand; don't carry it through copies
        state = self.__dict__.copy()
        state["_app"] = None
        return state

    def _parsl_app(self):
        if self._app is None:
            try:
                from parsl import python_app
            except ImportError as e:
                raise ImportError("ParslTaskDriver needs Parsl: pip install parsl") from e
            self._app = python_app(_run_on_worker, executors=self.executors)
        return self._app

    def map_compute(self, jobs:Sequence[tuple[Molecule, dict]],
                    callback:Callable[[int], None]|None=None) -> list[dict]:
        """
            Submit every job as a Parsl task, wait for all of them, and
            return the results in the same order as jobs.
            callback(n_done) is called as tasks finish, in whatever order
            they finish.
            If any task fails (after Parsl's retries), the others are still
            waited for, then a RuntimeError is raised from the first failure.
        """
        app = self._parsl_app()
        futures = [app(self.driver, mol, request) for mol, request in jobs]
        for n_done, _ in enumerate(as_completed(futures), 1):
            if callback is not None:
                callback(n_done)
        failures = [(i, f.exception()) for i, f in enumerate(futures)
                    if f.exception() is not None]
        if failures:
            i, exc = failures[0]
            raise RuntimeError(f"{len(failures)} of {len(futures)} Parsl tasks failed. "
                               f"First failure, job {i}: {exc!r}") from exc
        return [f.result() for f in futures]

    def compute(self, mol:Molecule, energy:bool=True, gradient:bool=False,
                hessian:bool=False) -> dict:
        # A single calculation also runs as a Parsl task
        request = {"energy": energy, "gradient": gradient, "hessian": hessian}
        return self.map_compute([(mol, request)])[0]

    def energy(self, mol:Molecule) -> float:
        return self.compute(mol, energy=True)["energy"]

    def gradient(self, mol:Molecule) -> np.ndarray:
        return self.compute(mol, energy=False, gradient=True)["gradient"]

    def hessian(self, mol:Molecule) -> np.ndarray:
        return self.compute(mol, energy=False, hessian=True)["hessian"]
