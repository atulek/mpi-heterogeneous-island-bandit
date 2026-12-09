"""
Online multi-armed bandit module for adaptive algorithm allocation across
heterogeneous MPI islands (A_bandit) and its matched random-reward control
(A_random).

All allocation decisions are computed centrally on MPI rank 0 at epoch
boundaries and broadcast to all islands. The allocator owns an independent
NumPy RandomState seeded from config.SEED, so enabling adaptation never
perturbs the per-island metaheuristic random streams.
"""
import numpy as np


def scheduled_tau(tau, decision):
    """
    Linearly annealed Boltzmann (softmax) temperature schedule.

    Parameters
    ----------
    tau : tuple[float, float, float]
        (tau_start, tau_end, tau_step).
    decision : int
        1-based decision index.
    """
    start, end, step = tau
    return max(end, start - step * (decision - 1))


def largest_remainder(expected, total):
    """
    Convert continuous expected counts summing to `total` into integer island
    quotas using Hamilton's largest-remainder method (deterministic tie-break
    in favor of the smaller arm index).
    """
    e = np.asarray(expected, dtype=np.float64)
    e = e * (total / e.sum())
    counts = np.floor(e + 1e-9).astype(int)
    frac = e - counts
    for idx in sorted(range(len(e)), key=lambda j: (-frac[j], j))[:total - int(counts.sum())]:
        counts[idx] += 1
    return counts


def normalized_ranks(values):
    """
    Map arbitrary real values to scale-invariant normalized ranks in [0, 1]
    (largest value -> 1.0, smallest -> 0.0; ties receive average rank).
    Returns 0.5 for all entries when values are identical or len <= 1.
    """
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n <= 1:
        return np.full(n, 0.5)
    order = np.argsort(v, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    for val in np.unique(v):
        idx = v == val
        ranks[idx] = ranks[idx].mean()
    return ranks / (n - 1)


class AlgorithmAllocator:
    """
    Stateless multi-armed bandit allocator for heterogeneous island models.

    At the end of each epoch:
      1. Compute scale-invariant two-component rank rewards in [0, 1]:
           r_i = (1 - w) * rank(own_gain_i) + w * rank(-end_cost_i)
         where own_gain_i measures relative improvement achieved strictly by
         island i's own metaheuristic steps (excluding gains from incoming
         migrants), and end_cost_i is island i's end-of-epoch best cost.
         In the matched random-reward control ("random"), each algorithm
         receives a uniform U[0, 1) reward per epoch while keeping all other
         mechanics (averaging, temperature schedule, quotas, floor, minimum-
         churn assignment) identical.
      2. Update each active arm's Q-value once per epoch using the mean reward
         across all islands running that arm (preventing high-quota arms from
         forgetting faster than low-quota arms):
           Q[a] <- Q[a] + alpha * (mean_r[a] - Q[a]).
      3. Anneal Boltzmann temperature tau and convert softmax probabilities
         into integer island quotas via deterministic largest-remainder
         rounding, enforcing a minimum floor of `min_islands` per algorithm.
      4. Assign target quotas with minimum churn: islands with the highest
         rewards retain their current algorithm while quota remains; only
         surplus islands switch algorithms (without resetting populations).
    """

    def __init__(self, arms, n_islands, learner_kind, alpha, tau, min_islands,
                 rng, cost_weight=0.5, q0=0.5):
        if learner_kind not in ("bandit", "random"):
            raise ValueError(f"Unsupported learner_kind: '{learner_kind}' (expected 'bandit' or 'random')")
        self.arms = list(arms)
        self.learner_kind = learner_kind
        self.alpha = alpha
        self.cost_weight = cost_weight
        self.n_islands = n_islands
        self.tau = tau
        self.n_decisions = 0
        self.current_tau = scheduled_tau(tau, 1)
        self.Q = np.full(len(self.arms), q0, dtype=np.float64)
        self.min_islands = min(min_islands, n_islands // max(len(self.arms), 1))
        self.rng = rng

    def _probs(self):
        z = self.Q / self.current_tau
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def _update(self, arm_indices, rewards):
        targets = {}
        for a, r in zip(arm_indices, rewards):
            targets.setdefault(a, []).append(float(r))
        for a, rs in targets.items():
            self.Q[a] += self.alpha * (float(np.mean(rs)) - self.Q[a])

    def decide(self, current, gains, costs):
        """
        Compute the next-epoch algorithm assignment for all islands.

        Parameters
        ----------
        current : list[str]
            Algorithm name executed by each island (ordered by MPI rank).
        gains : list[float]
            Relative own-step improvement per island during the finished epoch.
        costs : list[float]
            End-of-epoch best cost per island.

        Returns
        -------
        list[str]
            Assigned algorithm name per island for the next epoch.
        """
        n = self.n_islands
        arm_idx = [self.arms.index(a) for a in current]

        if self.learner_kind == "random":
            # Matched random-reward control (A_random): one U[0, 1) reward per
            # algorithm per epoch so the arm-level reward distribution has the
            # same spread rather than collapsing to 0.5 via averaging.
            alg_rewards = self.rng.rand(len(self.arms))
            rewards = np.array([alg_rewards[a] for a in arm_idx], dtype=np.float64)
            keep_key = self.rng.rand(n)
        else:
            w = self.cost_weight
            rewards = (
                (1.0 - w) * normalized_ranks(gains)
                + w * normalized_ranks(-np.asarray(costs, dtype=np.float64))
            )
            keep_key = rewards

        self._update(arm_idx, rewards)

        self.n_decisions += 1
        self.current_tau = scheduled_tau(self.tau, self.n_decisions)

        # Deterministic target quotas via largest-remainder rounding
        expected = np.zeros(len(self.arms), dtype=np.float64)
        p = self._probs()
        for _ in range(n):
            expected += p
        counts = largest_remainder(expected, n)

        # Enforce minimum floor per algorithm (n_min)
        while counts.min() < self.min_islands:
            counts[int(np.argmin(counts))] += 1
            counts[int(np.argmax(counts))] -= 1

        # Minimum-churn assignment: highest-reward islands keep their algorithm first
        quota = counts.copy()
        assigned = [None] * n
        for i in sorted(range(n), key=lambda j: (-keep_key[j], j)):
            if quota[arm_idx[i]] > 0:
                assigned[i] = arm_idx[i]
                quota[arm_idx[i]] -= 1

        rest = [a for a in range(len(self.arms)) for _ in range(quota[a])]
        self.rng.shuffle(rest)
        for i in range(n):
            if assigned[i] is None:
                assigned[i] = rest.pop()

        return [self.arms[a] for a in assigned]
