# Online Multi-Armed Bandit-Based Adaptive Algorithm Allocation in MPI-Based Heterogeneous Island Models

Official source code, benchmark suite, and raw experimental data for our MPI-based heterogeneous multi-island metaheuristic optimization framework with online multi-armed bandit adaptive island allocation (`A_bandit`).

## Overview

In parallel island-model metaheuristics, fixed homogeneous or static heterogeneous configurations allocate a rigid number of islands to each algorithm regardless of the problem landscape. This repository implements:

1. **Step-Based 32-Island Heterogeneous MPI Architecture (`island.py`, `migration.py`):**
   - Decouples candidate populations from metaheuristic operators so islands can switch algorithms mid-run without re-initializing solutions.
   - Four complementary stateless/resettable metaheuristics with equal per-iteration evaluation budgets ($N_{\text{pop}} = 100$ FE/iteration):
     - **ABC** (`ABC.py`): Artificial Bee Colony (50/50 employed–onlooker split, abandonment limit $L = 2D$)
     - **DE** (`DE.py`): Differential Evolution (`DE/rand/1/bin`, $F = 0.5$, $CR = 0.9$)
     - **TLBO** (`TLBO.py`): Teaching–Learning-Based Optimization (50/50 teacher–learner split)
     - **ARO** (`ARO.py`): Artificial Rabbits Optimization (global iteration schedule)
   - Unidirectional ring migration via deadlock-free `MPI.Sendrecv` every `MI = 50` iterations (`10%` migration rate, elitist acceptance, duplicate rejection).
2. **Online Scale-Invariant Multi-Armed Bandit Allocator (`learner.py`):**
   - Evaluates islands every `EPOCH = 100` iterations (24 decision points over 2,500 iterations) using a two-component rank reward combining own-step relative improvement and end-of-epoch best cost ($w = 0.5$).
   - Updates arm estimates once per epoch using arm-averaged rewards ($\alpha = 0.3$), converts annealed Boltzmann probabilities ($\tau: 0.2 \to 0.1$, step $0.01$) into integer quotas via deterministic largest-remainder rounding with minimum floor $n_{\min} = 2$, and reassigns islands with minimum churn.
   - Includes the matched random-reward control (`A_random`) that preserves every allocation mechanic while replacing rewards with uniform random numbers to isolate the contribution of online learning.

## Repository Structure

```text
.
├── config.py              # Central experiment & hyperparameter configuration
├── main.py                # MPI entry point and CLI interface
├── island.py              # Step-based island execution loop
├── migration.py           # Elitist duplicate-free ring migration & early stopping
├── learner.py             # Online rank-reward bandit (A_bandit) & control (A_random)
├── ABC.py                 # Step-based Artificial Bee Colony
├── DE.py                  # Step-based Differential Evolution (DE/rand/1/bin)
├── TLBO.py                # Step-based Teaching-Learning-Based Optimization
├── ARO.py                 # Step-based Artificial Rabbits Optimization
├── TestFunc.py            # CEC 2017 f1–f30 wrapper (E(x) = f_i(x) - 100*i)
├── analyze.py             # Reproduces Friedman, MWU, and paired Wilcoxon tables
├── scripts/
│   └── run_truba.slurm    # SLURM batch script for 32-rank HPC reproduction
├── cec2017/               # C++-verified CEC 2017 Python benchmark suite
├── results/
│   ├── D50/               # Untouched TRUBA raw outputs for all 12 models (D=50, 51 runs)
│   └── D100/              # Untouched TRUBA raw outputs for all 12 models (D=100, 51 runs)
├── requirements.txt
└── LICENSE
```

### Note on Bundled `cec2017/` Benchmark Suite

The `cec2017/` directory is derived from [`tilleyd/cec2017-py`](https://github.com/tilleyd/cec2017-py) (implementing Awad et al., 2016) and is bundled directly because three formula discrepancies identified against P. N. Suganthan's official C++ reference (`cec17_test_func.cpp`) were corrected (including the cyclic closure term `(x[-1], x[0])` in `expanded_schaffers_f6`). Bundling this verified suite guarantees exact numerical reproducibility.

## Installation

Python 3.10+ with an MPI runtime (e.g., Open MPI, MPICH, or MS-MPI) is required.

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Run Proposed `A_bandit` on CEC 2017 `f1` ($D = 50$, 32 MPI Islands)

```bash
mpirun -np 32 python main.py \
  --prob f1 --algs ABC,DE,TLBO,ARO \
  --rate 10 --interval 50 --placement random \
  --nvar 50 --npop 100 --maxit 2500 --repeat 51 --seed 42 \
  --adapt-alg --learner bandit
```

### 2. Run Matched Random-Reward Control (`A_random`)

```bash
mpirun -np 32 python main.py \
  --prob f1 --algs ABC,DE,TLBO,ARO \
  --rate 10 --interval 50 --placement random \
  --nvar 50 --npop 100 --maxit 2500 --repeat 51 --seed 42 \
  --adapt-alg --learner random
```

### 3. Run Fixed Heterogeneous Hybrid Baseline (Migration 10%)

```bash
mpirun -np 32 python main.py \
  --prob f1 --algs ABC,DE,TLBO,ARO \
  --rate 10 --interval 50 --placement random \
  --nvar 50 --npop 100 --maxit 2500 --repeat 51 --seed 42
```

### 4. Reproducing All 12 Models on an HPC Cluster (SLURM)

```bash
NVAR=50  MODE=all sbatch scripts/run_truba.slurm
NVAR=100 MODE=all sbatch scripts/run_truba.slurm
```

## Reproducing the Paper's Statistical Analysis

Raw untouched TRUBA experimental results for all **12 symmetric models** across all **29 CEC 2017 functions** (`f1`, `f3`–`f30`, 51 independent runs, `SEED = 42`) are included under `results/D50/` and `results/D100/`.

To recompute the exact 12-model Friedman mean ranks, per-function Mann–Whitney U (`+ / = / −`) counts, and 29-function paired Wilcoxon signed-rank $p$-values from the raw files:

```bash
python analyze.py results/D50
python analyze.py results/D100
```

### Summary of Headline Results

| Dimension | 12-Model Friedman ($\chi^2$, $p$) | `A_bandit` vs. Fixed Hybrid (MWU / Wilcoxon $p$) | `A_bandit` vs. `A_random` (MWU / Wilcoxon $p$) |
| :---: | :---: | :---: | :---: |
| **$D = 50$** | Rank `1.91` ($\chi^2 = 151.80$, $p = 6.40 \times 10^{-27}$) | `17 / 12 / 0` ($p = 1.94 \times 10^{-4}$) | `15 / 14 / 0` ($p = 1.70 \times 10^{-3}$) |
| **$D = 100$** | Rank `2.66` ($\chi^2 = 132.21$, $p = 6.21 \times 10^{-23}$) | `15 / 14 / 0` ($p = 2.76 \times 10^{-3}$) | `12 / 17 / 0` ($p = 2.03 \times 10^{-2}$) |

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

Numerical computations reported in this work were partially performed at TÜBİTAK ULAKBİM, High Performance and Grid Computing Center (TRUBA resources).
