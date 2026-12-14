import numpy as np
from .fake_ring_polymer import FakeRingPolymer
from .instanton import Instanton
from .partition_functions import rate, kappa

def optimize_rate(instanton:Instanton, reactant:FakeRingPolymer, 
                  opt_plan:dict) -> int:
    # Define rate convergence criteria as relative to absolute rate!
    print("Running rate optimization routine:")
    k_conv = 1e-4
    k_max_steps = 10
    print(f"\t{'k_conv':20s} = {k_conv:5.2e}")
    print(f"\t{'k_max_steps':20s} = {k_max_steps:5d}")
    working_dir = f"k_opt_{len(instanton.beads)}/"
    instanton.optimize(opt_plan, working_dir)
    instanton.evaluate_all_beads(der_lvl=2)
    instanton.save_state(working_dir + "final")
    k_old = rate(instanton, reactant)
    print(f"\t ***Rate computed: {k_old}")
    for i in range(k_max_steps):
        instanton.double_beads()
        instanton.restart_at = 0 # Reset in case of restart
        reactant.update_beadN(instanton.N)
        print(f"Beads doubled to {len(instanton.beads)}")
        working_dir = f"k_opt_{len(instanton.beads)}/"
        opt_plan["step_limit"] *= 2
        #opt_plan["hess_every"] = 5
        #opt_plan["opt_method"] = "nr"
        instanton.optimize(opt_plan, save_dir_prefix=working_dir)
        instanton.save_state(working_dir + "final")
        k_new = rate(instanton, reactant)
        print(f"\t ***Rate computed: {k_new:7.5e}  (old: {k_old:7.5e})")
        print(f"\t Rate conv ({k_conv}): {k_new - k_old: 5.2e}   {(k_new-k_old)*k_old:5.2e}")
        if np.isclose(k_new, k_old, rtol=k_conv):
            return 0
        k_old = k_new
    raise InterruptedError("Max number of iterations reached for k optimization.")

def _print_round_header(round_number:int, instanton:Instanton) -> None:
    title = (f"--- Round {round_number}: {len(instanton.beads)} half-ring beads "
             f"(N = {instanton.N}) ")
    print("\n" + title + "-" * max(0, 72 - len(title)))

def _print_kappa_summary(history:list[tuple[int, int, float]]) -> None:
    print("\nkappa vs. number of beads")
    print(f"  {'N/2':>6} {'N':>6} {'kappa':>14} {'rel. change':>12}")
    for i, (half, n, k) in enumerate(history):
        change = f"{(k - history[i-1][2]) / history[i-1][2]:12.2e}" if i else f"{'-':>12}"
        print(f"  {half:>6d} {n:>6d} {k:>14.6e} {change}")

def optimize_kappa(instanton:Instanton, TS:FakeRingPolymer,
                  opt_plan:dict) -> int:
    # Converge the tunneling factor kappa with respect to the number of beads:
    # optimize, compute kappa, double the beads, and repeat until kappa changes
    # by less than k_conv (relative).
    k_conv = 1e-2
    k_max_steps = 10
    print("=" * 72)
    print("Converging kappa with respect to the number of beads")
    print(f"  T = {instanton.T:.1f} K, relative tolerance {k_conv:.1e}, "
          f"at most {k_max_steps} bead doublings")
    print("=" * 72)
    history = []

    _print_round_header(1, instanton)
    working_dir = f"k_opt_{len(instanton.beads)}/"
    instanton.optimize(opt_plan, working_dir, print_opt_plan=True)
    instanton.evaluate_all_beads(der_lvl=2)
    instanton.save_state(working_dir + "final")
    k_old = kappa(instanton, TS)
    history.append((len(instanton.beads), instanton.N, k_old))
    print(f"  kappa = {k_old:.6e}")
    for i in range(k_max_steps):
        instanton.double_beads()
        instanton.restart_at = 0 # Reset in case of restart
        TS.update_beadN(instanton.N)
        _print_round_header(i + 2, instanton)
        working_dir = f"k_opt_{len(instanton.beads)}/"
        #opt_plan["step_limit"] *= 2
        #opt_plan["hess_every"] = 5
        #opt_plan["opt_method"] = "nr"
        instanton.optimize(opt_plan, save_dir_prefix=working_dir, print_opt_plan=False)
        instanton.evaluate_all_beads(der_lvl=2)
        instanton.save_state(working_dir + "final")
        k_new = kappa(instanton, TS)
        history.append((len(instanton.beads), instanton.N, k_new))
        print(f"  kappa = {k_new:.6e}   relative change {(k_new - k_old) / k_old:+.2e} "
              f"(tolerance {k_conv:.1e})")
        if np.isclose(k_new, k_old, rtol=k_conv):
            _print_kappa_summary(history)
            print(f"Converged: kappa = {k_new:.6e} with N = {instanton.N} beads.")
            return 0
        k_old = k_new
    _print_kappa_summary(history)
    raise InterruptedError("Max number of iterations reached for k optimization.")
