"""
Experiment and algorithm configuration for the MPI-based heterogeneous
multi-island metaheuristic framework with online multi-armed bandit
algorithm allocation.

All default values correspond to the benchmark experiments reported in
the manuscript (CEC 2017, 32 islands, 51 independent runs, SEED=42).
Any parameter can be overridden via CLI flags in main.py.
"""

# --- 1. General Experiment Parameters ---
PROBLEM_NAME = "f1"       # CEC 2017 benchmark function ("f1".."f30"; f2 is excluded by CEC 2017 standard)
REPEAT = 51               # Number of independent runs
MAX_IT = 2500             # Maximum iterations per run (250,000 FE/island excl. initial population; 8,000,000 total FE on 32 islands)
N_POP = 100               # Population size per island
N_VAR = 50                # Problem dimensionality (50 or 100 in paper experiments)
# Base reproducibility seed: each MPI rank is seeded with SEED + rank once before the run loop.
# Set to None for non-deterministic execution.
SEED = 42

# --- 2. Island Migration and Pool Parameters ---
MIG_RATE = 10             # Migration rate (%) -> 10% of N_POP = 10 migrants per migration event (0 disables migration)
MIG_INTERVAL = 50         # Fixed migration interval in iterations (49 migrations over 2500 iterations: it=50..2450)

# Metaheuristic algorithm pool (4 complementary stateless/resettable algorithms).
# On 32 islands, each algorithm initially receives 8 islands.
ALGORITHMS = ["ABC", "DE", "TLBO", "ARO"]

# Initial assignment of algorithms to MPI ranks:
#   "random"    : Balanced random permutation broadcast by rank 0 at the start of each run (paper default)
#   "ordered"   : Round-robin assignment (rank % num_algs)
#   "clustered" : Contiguous equal-sized blocks
PLACEMENT = "random"

# Default output directory for experiment results
OUTPUT_DIR = "results"

# --- 3. Online Rank-Reward Bandit Allocator Parameters (AHIM / AHIM-R) ---
# When ADAPT_ALG is False, island assignments remain fixed throughout the run (HIM).
ADAPT_ALG = False         # Enable epoch-end online algorithm allocation across islands
LEARNER = "bandit"        # "bandit" (proposed AHIM) or "random" (matched random-reward control AHIM-R)

EPOCH = 100               # Decision epoch length in iterations (24 decision points over 2500 iterations)
MIN_ISLANDS_PER_ALG = 2   # Minimum number of islands reserved per algorithm (n_min = 2)
REWARD_COST_WEIGHT = 0.5  # Weight w of end-of-epoch cost rank in two-component rank reward (1 - w for own-gain rank)

# Pre-specified bandit hyperparameters (fixed across all functions and both dimensions D=50, 100):
LEARN_ALPHA = 0.3         # Exponential recency-weighted step size (non-stationary reward tracking)
LEARN_TAU_START = 0.2     # Initial Boltzmann (softmax) temperature at decision 1
LEARN_TAU_END = 0.1       # Final Boltzmann temperature (reached at decision 11 / iteration 1100)
LEARN_TAU_STEP = 0.01     # Linear temperature decrement per decision

# --- 4. Algorithm-Specific Parameters ---
DE_PARAMS = {
    "F": 0.5,             # Differential mutation scaling factor
    "cp": 0.9,            # Binomial crossover probability (CR)
}

ABC_PARAMS = {
    "L": None,            # Scout abandonment limit; defaults to 2 * N_VAR (2D) when None
}
