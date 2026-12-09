"""
Step-based Artificial Bee Colony (ABC) algorithm.

Reference:
    Karaboga, D., & Basturk, B. (2007). A powerful and efficient algorithm for
    numerical function optimization: artificial bee colony (ABC) algorithm.
    Journal of Global Optimization, 39(3), 459-471.

Design notes for heterogeneous island execution:
    - To match the per-iteration evaluation budget (N_POP FE/iteration) of
      single-phase algorithms (DE, ARO), the employed and onlooker phases each
      perform N_POP // 2 evaluations per iteration.
    - The abandonment limit defaults to L = 2 * D (2 * nvar) so scout bees
      remain active within 2500 iterations.
    - Failure counters ("fc") are stored per individual and reset whenever an
      island switches to ABC via on_enter().
"""
import numpy as np


class ABC:
    name = "ABC"

    def __init__(self, test_func, maxit, npop, nvar, L=None):
        self.costfunc = test_func.costfunc
        self.varmin = test_func.varmin
        self.varmax = test_func.varmax
        self.maxit = maxit
        self.npop = npop
        self.nvar = nvar
        self.n_employed = npop // 2
        self.nonlookerpop = npop - self.n_employed
        self.L = L if L is not None else 2 * self.nvar

    def make_ind(self, pos, cost):
        return {"position": pos, "cost": cost, "fc": 0}

    def on_enter(self, pop):
        """Reset abandonment failure counters when an island starts or switches to ABC."""
        for ind in pop:
            ind["fc"] = 0
        return pop

    def step(self, pop, bestsol, it):
        # 1. Employed Bee Phase (N_POP // 2 evaluations)
        employed_indices = np.random.choice(self.npop, self.n_employed, replace=False)
        for i in employed_indices:
            k = self._select_random_index_excluding(i)
            j = np.random.randint(0, self.nvar)
            phi = np.random.uniform(-1, 1)
            new_pos = pop[i]["position"].copy()
            val = pop[i]["position"][j] + phi * (pop[i]["position"][j] - pop[k]["position"][j])
            new_pos[j] = np.clip(val, self.varmin, self.varmax)
            new_cost = self.costfunc(new_pos)
            if new_cost <= pop[i]["cost"]:
                pop[i]["position"] = new_pos
                pop[i]["cost"] = new_cost
                pop[i]["fc"] = 0
            else:
                pop[i]["fc"] += 1

        # Compute selection probabilities via exponential fitness scaling
        costs = np.array([ind["cost"] for ind in pop], dtype=np.float64)
        meancost = np.mean(costs)
        if meancost != 0:
            F = np.exp(-costs / meancost)
        else:
            F = np.ones(self.npop, dtype=np.float64)
        cum_P = np.cumsum(F)
        sum_P = cum_P[-1]

        # 2. Onlooker Bee Phase (N_POP - N_POP // 2 evaluations)
        for _ in range(self.nonlookerpop):
            i = int(np.searchsorted(cum_P, sum_P * np.random.rand()))
            k = self._select_random_index_excluding(i)
            j = np.random.randint(0, self.nvar)
            phi = np.random.uniform(-1, 1)
            new_pos = pop[i]["position"].copy()
            val = pop[i]["position"][j] + phi * (pop[i]["position"][j] - pop[k]["position"][j])
            new_pos[j] = np.clip(val, self.varmin, self.varmax)
            new_cost = self.costfunc(new_pos)
            if new_cost <= pop[i]["cost"]:
                pop[i]["position"] = new_pos
                pop[i]["cost"] = new_cost
                pop[i]["fc"] = 0
            else:
                pop[i]["fc"] += 1

        # 3. Scout Bee Phase
        for i in range(self.npop):
            if pop[i]["fc"] >= self.L:
                pop[i]["position"] = np.random.uniform(self.varmin, self.varmax, self.nvar)
                pop[i]["cost"] = self.costfunc(pop[i]["position"])
                pop[i]["fc"] = 0

        # Update island best solution
        for i in range(self.npop):
            if pop[i]["cost"] < bestsol["cost"]:
                bestsol["position"] = pop[i]["position"].copy()
                bestsol["cost"] = pop[i]["cost"]
        return pop

    def _select_random_index_excluding(self, exclude_idx):
        k = np.random.randint(0, self.npop - 1)
        if k >= exclude_idx:
            k += 1
        return k
