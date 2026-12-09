"""
Step-based Artificial Rabbits Optimization (ARO) algorithm.

Reference:
    Wang, L., Cao, Q., Zhang, Z., Mirjalili, S., & Zhao, W. (2022). Artificial
    rabbits optimization: A new bio-inspired meta-heuristic algorithm for
    solving engineering optimization problems. Engineering Applications of
    Artificial Intelligence, 114, 105082.

Design notes for heterogeneous island execution:
    - Verified line-by-line against the authors' official MATLAB implementation.
    - Stateless across iterations: the energy factor A and running length L
      depend only on the global iteration index t = it + 1, so an island that
      switches to ARO mid-run immediately adopts the exploration-exploitation
      balance corresponding to the current search stage.
"""
import numpy as np


class ARO:
    name = "ARO"

    def __init__(self, test_func, maxit, npop, nvar):
        self.costfunc = test_func.costfunc
        self.nvar = nvar
        self.varmin = test_func.varmin
        self.varmax = test_func.varmax
        self.maxit = maxit
        self.npop = npop

    def make_ind(self, pos, cost):
        return {"position": pos, "cost": cost}

    def on_enter(self, pop):
        return pop

    def _space_bound(self, x):
        """Re-initialize out-of-bounds coordinates uniformly within [varmin, varmax]."""
        out = (x > self.varmax) | (x < self.varmin)
        if out.any():
            x = np.where(out, np.random.uniform(self.varmin, self.varmax, self.nvar), x)
        return x

    def step(self, pop, bestsol, it):
        t = it + 1  # 1-based iteration index matching the reference implementation
        theta = 2.0 * (1.0 - t / self.maxit)

        for i in range(self.npop):
            x = pop[i]["position"]

            L = (np.e - np.exp(((t - 1) / self.maxit) ** 2)) * np.sin(2.0 * np.pi * np.random.rand())
            rd = int(np.ceil(np.random.rand() * self.nvar))
            c = np.zeros(self.nvar)
            c[np.random.permutation(self.nvar)[:rd]] = 1.0
            R = L * c

            A = 2.0 * np.log(1.0 / np.random.rand()) * theta
            if A > 1.0:
                # Detour foraging (exploration): move toward a randomly chosen peer
                j = np.random.randint(self.npop - 1)
                if j >= i:
                    j += 1
                xj = pop[j]["position"]
                new_pos = xj + R * (x - xj) + np.round(0.5 * (0.05 + np.random.rand())) * np.random.randn()
            else:
                # Random hiding (exploitation): move toward a randomly constructed burrow
                g = np.zeros(self.nvar)
                g[np.random.randint(self.nvar)] = 1.0
                H = ((self.maxit - t + 1) / self.maxit) * np.random.randn()
                b = x + H * g * x
                new_pos = x + R * (np.random.rand() * b - x)

            new_pos = self._space_bound(new_pos)
            new_cost = self.costfunc(new_pos)

            if new_cost < pop[i]["cost"]:
                pop[i] = {"position": new_pos, "cost": new_cost}
                if new_cost < bestsol["cost"]:
                    bestsol["position"] = new_pos.copy()
                    bestsol["cost"] = new_cost
        return pop
