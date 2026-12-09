"""
Step-based Differential Evolution (DE/rand/1/bin) algorithm.

Reference:
    Storn, R., & Price, K. (1997). Differential Evolution - A Simple and
    Efficient Heuristic for Global Optimization over Continuous Spaces.
    Journal of Global Optimization, 11(4), 341-359.

Design notes for heterogeneous island execution:
    - Stateless across iterations: operates directly on the island's shared
      population list with N_POP function evaluations per step().
"""
import numpy as np
from migration import apply_bound


class DE:
    name = "DE"

    def __init__(self, test_func, maxit, npop, nvar, F, cp):
        self.costfunc = test_func.costfunc
        self.nvar = nvar
        self.varmin = test_func.varmin
        self.varmax = test_func.varmax
        self.maxit = maxit
        self.npop = npop
        self.F = F
        self.cp = cp

    def make_ind(self, pos, cost):
        return {"position": pos, "cost": cost}

    def on_enter(self, pop):
        """Called when an island starts or switches to DE (no extra per-individual state)."""
        return pop

    def step(self, pop, bestsol, it):
        for i in range(self.npop):
            x = pop[i]["position"]

            # Select 3 distinct donor indices (a, b, c) excluding i
            idxs = np.random.choice(self.npop - 1, 3, replace=False)
            idxs[idxs >= i] += 1
            a, b, c = idxs[0], idxs[1], idxs[2]

            # DE/rand/1 mutation with box boundary clipping
            y = pop[a]["position"] + self.F * (pop[b]["position"] - pop[c]["position"])
            y = apply_bound(y, self.varmin, self.varmax)

            # Binomial crossover (vectorized; guarantees at least one mutated coordinate)
            mask = np.random.rand(self.nvar) <= self.cp
            mask[np.random.randint(self.nvar)] = True
            z = np.where(mask, y, x)

            new_cost = self.costfunc(z)

            # Greedy selection
            if new_cost < pop[i]["cost"]:
                pop[i] = {"position": z, "cost": new_cost}
                if new_cost < bestsol["cost"]:
                    bestsol["position"] = z.copy()
                    bestsol["cost"] = new_cost
        return pop
