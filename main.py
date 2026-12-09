"""
MPI entry point for the heterogeneous multi-island metaheuristic framework
with online multi-armed bandit adaptive algorithm allocation.

Examples
--------
Fixed Heterogeneous Island Model — HIM (32 islands, CEC 2017 f1, D=50, 51 runs):
    mpirun -np 32 python main.py --prob f1 --algs ABC,DE,TLBO,ARO --rate 10 --interval 50 --nvar 50 --repeat 51

Adaptive Heterogeneous Island Model — AHIM (proposed):
    mpirun -np 32 python main.py --prob f1 --algs ABC,DE,TLBO,ARO --rate 10 --interval 50 --nvar 50 --repeat 51 --adapt-alg --learner bandit

AHIM with Random rewards — AHIM-R (matched control):
    mpirun -np 32 python main.py --prob f1 --algs ABC,DE,TLBO,ARO --rate 10 --interval 50 --nvar 50 --repeat 51 --adapt-alg --learner random
"""
import os
import argparse
import numpy as np
from mpi4py import MPI

import config
from TestFunc import TestFunc
from ABC import ABC
from DE import DE
from TLBO import TLBO
from ARO import ARO
from island import Island


def parse_cli_overrides():
    """Parse optional CLI arguments and override defaults in config.py."""
    parser = argparse.ArgumentParser(
        description="MPI-Based Heterogeneous Island Model with Online Multi-Armed Bandit Allocation"
    )
    parser.add_argument("--prob", type=str, default=None, help="CEC 2017 function code (f1..f30) or name")
    parser.add_argument("--algs", type=str, default=None, help="Comma-separated algorithm pool (e.g., ABC,DE,TLBO,ARO)")
    parser.add_argument("--rate", type=int, default=None, help="Migration rate in percent (0 disables migration)")
    parser.add_argument("--interval", type=int, default=None, help="Fixed migration interval in iterations")
    parser.add_argument("--placement", type=str, default=None, help="Initial island assignment: random, ordered, clustered")
    parser.add_argument("--adapt-alg", action="store_true", help="Enable epoch-end online algorithm allocation")
    parser.add_argument("--learner", type=str, default=None, help="Allocator mode: bandit (AHIM) or random (AHIM-R)")
    parser.add_argument("--epoch", type=int, default=None, help="Decision epoch length in iterations")
    parser.add_argument("--nvar", type=int, default=None, help="Problem dimensionality (D)")
    parser.add_argument("--npop", type=int, default=None, help="Population size per island")
    parser.add_argument("--maxit", type=int, default=None, help="Maximum iterations per run")
    parser.add_argument("--repeat", type=int, default=None, help="Number of independent runs")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed (each rank uses SEED + rank)")
    parser.add_argument("--outdir", type=str, default=None, help="Custom output directory")

    args = parser.parse_args()

    if args.prob is not None:
        config.PROBLEM_NAME = args.prob
    if args.algs is not None:
        config.ALGORITHMS = [a.strip() for a in args.algs.split(",") if a.strip()]
    if args.rate is not None:
        config.MIG_RATE = args.rate
    if args.interval is not None:
        config.MIG_INTERVAL = args.interval
    if args.placement is not None:
        config.PLACEMENT = args.placement
    if args.adapt_alg:
        config.ADAPT_ALG = True
    if args.learner is not None:
        config.LEARNER = args.learner.lower()
    if args.epoch is not None:
        config.EPOCH = args.epoch
    if args.nvar is not None:
        config.N_VAR = args.nvar
    if args.npop is not None:
        config.N_POP = args.npop
    if args.maxit is not None:
        config.MAX_IT = args.maxit
    if args.repeat is not None:
        config.REPEAT = args.repeat
    if args.seed is not None:
        config.SEED = args.seed

    return args.outdir


def validate_config(size):
    """Validate configuration consistency before launching optimization."""
    if config.LEARNER not in ("bandit", "random"):
        raise ValueError(f"Unsupported learner: '{config.LEARNER}' (expected 'bandit' or 'random')")
    if len(config.ALGORITHMS) < 2 or size < 2:
        config.ADAPT_ALG = False
    if config.ADAPT_ALG and size < len(config.ALGORITHMS):
        raise ValueError("Number of MPI islands must be at least the number of algorithms when --adapt-alg is enabled.")


def create_algorithms(test_func):
    """Instantiate step-based metaheuristics listed in config.ALGORITHMS."""
    common = dict(test_func=test_func, maxit=config.MAX_IT, npop=config.N_POP, nvar=config.N_VAR)
    builders = {
        "ABC": lambda: ABC(L=config.ABC_PARAMS.get("L", None), **common),
        "DE": lambda: DE(F=config.DE_PARAMS["F"], cp=config.DE_PARAMS["cp"], **common),
        "TLBO": lambda: TLBO(**common),
        "ARO": lambda: ARO(**common),
    }
    alg_instances = {}
    for name in config.ALGORITHMS:
        if name not in builders:
            raise ValueError(f"Unknown algorithm: '{name}' (available: {', '.join(builders)})")
        alg_instances[name] = builders[name]()
    return alg_instances


def select_algorithm_for_rank(rank, size, alg_list, placement, comm):
    """Assign an initial algorithm to MPI `rank` according to `placement`."""
    num_algs = len(alg_list)
    placement = placement.lower()

    if placement == "ordered":
        return alg_list[rank % num_algs]
    elif placement == "clustered":
        idx = min(int(rank * num_algs / size), num_algs - 1)
        return alg_list[idx]
    elif placement == "random":
        if rank == 0:
            balanced_pool = [alg_list[r % num_algs] for r in range(size)]
            perm = np.random.permutation(size)
            assigned = [balanced_pool[i] for i in perm]
        else:
            assigned = None
        assigned = comm.bcast(assigned, root=0)
        return assigned[rank]
    else:
        raise ValueError(f"Unknown placement mode: '{placement}' (expected 'random', 'ordered', or 'clustered')")


def write_results(filepath, test_func, size, all_last_costs, all_stop_its, mean_costs, total_time):
    """Write summary statistics, per-run final errors, and mean convergence curve."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    min_val = np.min(all_last_costs)
    max_val = np.max(all_last_costs)
    median_val = np.median(all_last_costs)
    mean_val = np.mean(all_last_costs)
    ddof = 1 if len(all_last_costs) > 1 else 0
    std_val = np.std(all_last_costs, ddof=ddof)
    min_it = int(np.min(all_stop_its))
    max_it = int(np.max(all_stop_its))
    mean_it = float(np.mean(all_stop_its))
    fe_per_island = (config.MAX_IT + 1) * config.N_POP
    total_fe = size * fe_per_island
    avg_time = total_time / max(len(all_last_costs), 1)
    adapt_str = "alg" if config.ADAPT_ALG else "none"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"File: {os.path.basename(filepath)}\n")
        f.write(f"Problem: {test_func.code} ({test_func.name})\n")
        f.write(f"Algorithms: {', '.join(config.ALGORITHMS)}\n")
        f.write(f"Placement: {config.PLACEMENT}\n")
        f.write(f"Islands= {size}\n")
        f.write(f"Population size (nPop)= {config.N_POP}\n")
        f.write(f"Dimension (nVar)= {config.N_VAR}\n")
        f.write(f"Max iterations (maxIt)= {config.MAX_IT}\n")
        f.write(f"FE per island= {fe_per_island}\n")
        f.write(f"Total FE (All Islands)= {total_fe}\n")
        f.write(f"Migration Rate (%)= {config.MIG_RATE}\n")
        f.write(f"Migration Interval= {config.MIG_INTERVAL}\n")
        f.write("Migration Topology= ring\n")
        f.write(f"Adaptation= {adapt_str}\n")
        if config.ADAPT_ALG:
            f.write(f"Learner= {config.LEARNER}\n")
            f.write(f"Epoch= {config.EPOCH}\n")
            f.write(
                f"Bandit hyperparameters= alpha {config.LEARN_ALPHA}, "
                f"tau {config.LEARN_TAU_START}->{config.LEARN_TAU_END} (step {config.LEARN_TAU_STEP}), "
                f"min_islands {config.MIN_ISLANDS_PER_ALG}, cost_weight {config.REWARD_COST_WEIGHT}\n"
            )
        f.write(f"Repetitions= {config.REPEAT}\n")
        f.write(f"Seed= {config.SEED}\n")
        f.write(f"Mean runtime per run (s)= {avg_time:.4f}\n")
        f.write(f"Total wall-clock time (s)= {total_time:.4f}\n\n")

        f.write(f"Min value=    {min_val}\n")
        f.write(f"Max value=    {max_val}\n")
        f.write(f"Median value= {median_val}\n")
        f.write(f"Mean value=   {mean_val}\n")
        f.write(f"Std value=    {std_val}\n")
        f.write(f"Min iter=     {min_it}\n")
        f.write(f"Max iter=     {max_it}\n")
        f.write(f"Mean iter=    {mean_it:.2f}\n\n\n")

        f.write("Per-run results (Cost\tStopIter)\n")
        for val, stop_it in zip(all_last_costs, all_stop_its):
            f.write(f"{val}\t{stop_it}\n")

        f.write("\n\nMean convergence curve (Best cost per iteration)\n")
        for val in mean_costs:
            f.write(f"{val}\n")


def write_learning_log(filepath, logs):
    """Write mean island allocation per algorithm across epochs to CSV."""
    alloc = np.array([lg["alloc"] for lg in logs], dtype=np.float64)  # (repeat, n_epochs, n_algs)
    n_epochs = alloc.shape[1]
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        f.write("epoch,start_iteration,active_runs," + ",".join(f"islands_{a}" for a in config.ALGORITHMS) + "\n")
        for e in range(n_epochs):
            valid = ~np.isnan(alloc[:, e, 0])
            n_valid = int(valid.sum())
            if n_valid == 0:
                continue
            mean_alloc = alloc[valid, e, :].mean(axis=0)
            f.write(f"{e + 1},{e * config.EPOCH},{n_valid}," + ",".join(f"{x:.3f}" for x in mean_alloc) + "\n")


def main():
    custom_outdir = parse_cli_overrides()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()
    validate_config(size)

    # Seed each MPI rank once before the repetition loop for exact reproducibility
    if config.SEED is not None:
        np.random.seed(config.SEED + rank)
    else:
        np.random.seed(None)

    test_func = TestFunc().get_function(config.PROBLEM_NAME)
    mrate = int(config.N_POP / 100.0 * config.MIG_RATE)

    island = Island(test_func, create_algorithms(test_func), comm, size, rank, mrate)

    if rank == 0:
        all_costs = np.empty((config.REPEAT, config.MAX_IT), dtype=np.float64)
        all_last_costs = np.empty(config.REPEAT, dtype=np.float64)
        all_stop_its = np.empty(config.REPEAT, dtype=np.int32)
        logs = []
        t_start = MPI.Wtime()

    for rpt in range(config.REPEAT):
        alg_name = select_algorithm_for_rank(rank, size, config.ALGORITHMS, config.PLACEMENT, comm)
        bestcost, log = island.run(alg_name, rpt)

        if rank == 0:
            all_last_costs[rpt] = bestcost[-1]
            all_costs[rpt] = bestcost
            all_stop_its[rpt] = int(np.argmax(bestcost <= 0.0)) + 1 if bestcost[-1] <= 0.0 else config.MAX_IT
            if log is not None:
                logs.append(log)

    if rank == 0:
        total_time = MPI.Wtime() - t_start
        mean_costs = np.mean(all_costs, axis=0)
        min_cost = np.min(all_last_costs)
        max_cost = np.max(all_last_costs)
        median_cost = np.median(all_last_costs)
        mean_cost = np.mean(all_last_costs)
        mean_stop_it = np.mean(all_stop_its)

        mig_status = "no" if (mrate == 0 or config.MIG_INTERVAL >= config.MAX_IT) else "yes"
        algs_tag = "-".join(config.ALGORITHMS)
        ad_tag = f"_adapt-alg-{config.LEARNER}" if config.ADAPT_ALG else ""
        filename = (
            f"{test_func.code}_{test_func.name}_{algs_tag}_{config.PLACEMENT}"
            f"_rate-{config.MIG_RATE}_int-{config.MIG_INTERVAL}{ad_tag}_{mig_status}.txt"
        )

        if custom_outdir is not None:
            target_dir = custom_outdir
        else:
            exp_folder = f"p{size}_dim{config.N_VAR}_it{config.MAX_IT}_rep{config.REPEAT}"
            target_dir = os.path.join(config.OUTPUT_DIR, exp_folder)

        filepath = os.path.join(target_dir, filename)

        print(f"--- Results ({filename}) ---")
        print(
            f"Min: {min_cost:.6e} | Median: {median_cost:.6e} | Mean: {mean_cost:.6e} | "
            f"Max: {max_cost:.6e} | MeanIter: {mean_stop_it:.1f} | WallTime: {total_time:.2f}s"
        )

        write_results(filepath, test_func, size, all_last_costs, all_stop_its, mean_costs, total_time)
        if logs:
            write_learning_log(filepath[:-4] + "_learning.csv", logs)


if __name__ == "__main__":
    main()
