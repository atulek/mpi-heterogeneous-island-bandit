"""
Step-based Teaching-Learning-Based Optimization (TLBO) algorithm.

Reference:
    Rao, R. V., Savsani, V. J., & Vakharia, D. P. (2011). Teaching-learning-based
    optimization: A novel method for constrained mechanical design optimization
    problems. Computer-Aided Design, 43(3), 303-315.

Design notes for heterogeneous island execution:
    - Parameter-free and stateless across iterations.
    - To keep the per-iteration evaluation cost strictly equal to N_POP FE
      (matching DE and ARO), the population is randomly partitioned at each
      iteration into two disjoint halves: N_POP // 2 individuals undergo the
      Teacher Phase and the remaining individuals undergo the Learner Phase.
"""
import numpy as np
from migration import apply_bound


class TLBO:
    name = "TLBO"

    def __init__(self, test_func, maxit, npop, nvar):
        self.costfunc = test_func.costfunc
        self.nvar = nvar
        self.varmin = test_func.varmin
        self.varmax = test_func.varmax
        self.maxit = maxit
        self.npop = npop
        self.n_teacher = npop // 2
        self.n_learner = npop - self.n_teacher

    def make_ind(self, pos, cost):
        return {"position": pos, "cost": cost}

    def on_enter(self, pop):
        return pop

    def step(self, pop, bestsol, it):
        perm = np.random.permutation(self.npop)
        teacher_indices = perm[:self.n_teacher]
        learner_indices = perm[self.n_teacher:]

        # 1. Teacher Phase (N_POP // 2 evaluations)
        mean_pos = np.mean([ind["position"] for ind in pop], axis=0)
        teacher = min(pop, key=lambda x: x["cost"])["position"]

        for i in teacher_indices:
            tf = np.random.randint(1, 3)  # Teaching factor in {1, 2}
            r = np.random.rand(self.nvar)
            new_pos = pop[i]["position"] + r * (teacher - tf * mean_pos)
            new_pos = apply_bound(new_pos, self.varmin, self.varmax)
            new_cost = self.costfunc(new_pos)

            if new_cost < pop[i]["cost"]:
                pop[i] = {"position": new_pos, "cost": new_cost}
                if new_cost < bestsol["cost"]:
                    bestsol["position"] = new_pos.copy()
                    bestsol["cost"] = new_cost

        # 2. Learner Phase (N_POP - N_POP // 2 evaluations)
        for i in learner_indices:
            j = np.random.randint(self.npop - 1)
            if j >= i:
                j += 1

            r = np.random.rand(self.nvar)
            if pop[i]["cost"] < pop[j]["cost"]:
                new_pos = pop[i]["position"] + r * (pop[i]["position"] - pop[j]["position"])
            else:
                new_pos = pop[i]["position"] + r * (pop[j]["position"] - pop[i]["position"])

            new_pos = apply_bound(new_pos, self.varmin, self.varmax)
            new_cost = self.costfunc(new_pos)

            if new_cost < pop[i]["cost"]:
                pop[i] = {"position": new_pos, "cost": new_cost}
                if new_cost < bestsol["cost"]:
                    bestsol["position"] = new_pos.copy()
                    bestsol["cost"] = new_cost
        return pop
