"""
Step-based MPI island execution loop.

The population is owned by the island rather than by individual algorithms,
allowing seamless mid-run algorithm switching without re-initializing
candidate solutions. Each iteration executes:
    1. One metaheuristic step (N_POP function evaluations)
    2. Elitist duplicate-free ring migration (when it % MIG_INTERVAL == 0)
    3. Best-cost recording and synchronized CEC 2017 early-stopping check
    4. At epoch boundaries (when ADAPT_ALG is enabled), rank 0 gathers island
       statistics, updates the online bandit allocator, and broadcasts the
       next-epoch algorithm assignment.
"""
import numpy as np
from mpi4py import MPI

import config
from migration import is_migration_step, perform_migration, should_stop_early
from learner import AlgorithmAllocator


def _relative(delta, start_cost):
    """Compute scale-invariant non-negative relative improvement over an epoch."""
    if not np.isfinite(start_cost) or start_cost == 0.0:
        return 0.0
    return max(float(delta) / abs(float(start_cost)), 0.0)


class Island:

    def __init__(self, test_func, algs, comm, psize, myrank, mrate):
        self.costfunc = test_func.costfunc
        self.varmin = test_func.varmin
        self.varmax = test_func.varmax
        self.algs = algs
        self.comm = comm
        self.psize = psize
        self.myrank = myrank
        self.mrate = mrate
        self.npop = config.N_POP
        self.nvar = config.N_VAR
        self.maxit = config.MAX_IT
        self.n_epochs = int(np.ceil(self.maxit / config.EPOCH))

    def run(self, alg_name, run_index):
        """
        Execute one independent optimization run on this island.

        Parameters
        ----------
        alg_name : str
            Initial algorithm assigned to this MPI rank.
        run_index : int
            0-based independent repetition index (used to seed rank 0's allocator RNG).

        Returns
        -------
        tuple[np.ndarray or None, dict or None]
            (gBests, log) populated on rank 0 (None on worker ranks).
            log["alloc"] has shape (n_epochs, n_algs) recording island counts per epoch.
        """
        npop, nvar, maxit = self.npop, self.nvar, self.maxit
        adapt_alg = config.ADAPT_ALG and len(self.algs) > 1 and self.psize > 1
        interval = config.MIG_INTERVAL

        # Initialize local island population uniformly in [varmin, varmax]^nvar
        bestsol = {"position": None, "cost": np.inf}
        pop = [None] * npop
        for i in range(npop):
            pos = np.random.uniform(self.varmin, self.varmax, nvar)
            cost = self.costfunc(pos)
            pop[i] = {"position": pos, "cost": cost}
            if cost < bestsol["cost"]:
                bestsol = {"position": pos.copy(), "cost": cost}

        alg = self.algs[alg_name]
        pop = alg.on_enter(pop)

        # Initialize centralized allocator on rank 0 (fresh state for each independent run)
        allocator = log = None
        if adapt_alg and self.myrank == 0:
            seed = None if config.SEED is None else config.SEED + 7919 * (run_index + 1)
            rng = np.random.RandomState(seed)
            names = list(self.algs.keys())
            tau = (config.LEARN_TAU_START, config.LEARN_TAU_END, config.LEARN_TAU_STEP)
            allocator = AlgorithmAllocator(
                names, self.psize, config.LEARNER, config.LEARN_ALPHA,
                tau, config.MIN_ISLANDS_PER_ALG, rng,
                cost_weight=config.REWARD_COST_WEIGHT,
            )
            log = {"alloc": np.full((self.n_epochs, len(names)), np.nan)}

        if adapt_alg:
            current = self.comm.gather(alg_name, root=0)
            if self.myrank == 0:
                log["alloc"][0] = [current.count(a) for a in self.algs]

        bestcost = np.empty(maxit, dtype=np.float64)
        gBests = np.empty(maxit, dtype=np.float64) if self.myrank == 0 else None

        epoch_start_cost = bestsol["cost"]
        own_gain = 0.0  # Improvement achieved strictly by this island's own metaheuristic steps

        for it in range(maxit):
            before = bestsol["cost"]
            pop = alg.step(pop, bestsol, it)
            own_gain += before - bestsol["cost"]

            if is_migration_step(self.mrate, interval, it):
                pop, _ = perform_migration(
                    pop, bestsol, npop, nvar, self.mrate,
                    self.comm, self.myrank, self.psize, it,
                    make_ind=alg.make_ind,
                )

            bestcost[it] = bestsol["cost"]
            if should_stop_early(bestcost, it, interval, self.comm):
                break

            # Online epoch-end algorithm allocation decision
            if adapt_alg and (it + 1) % config.EPOCH == 0 and (it + 1) < maxit:
                stats = (alg_name, _relative(own_gain, epoch_start_cost), float(bestsol["cost"]))
                stats = self.comm.gather(stats, root=0)
                new_algs = None
                if self.myrank == 0:
                    new_algs = allocator.decide(
                        [s[0] for s in stats],
                        [s[1] for s in stats],
                        [s[2] for s in stats],
                    )
                    e = (it + 1) // config.EPOCH
                    log["alloc"][e] = [new_algs.count(a) for a in self.algs]
                new_algs = self.comm.bcast(new_algs, root=0)
                if new_algs[self.myrank] != alg_name:
                    alg_name = new_algs[self.myrank]
                    alg = self.algs[alg_name]
                    pop = alg.on_enter(pop)
                epoch_start_cost = bestsol["cost"]
                own_gain = 0.0

        # Reduce global best convergence curve across all islands onto rank 0
        self.comm.Reduce([bestcost, MPI.DOUBLE], [gBests, MPI.DOUBLE], op=MPI.MIN, root=0)
        return gBests, log
