# Adaptive Heterogeneous Island Model (`AHIM`): Online Multi-Armed Bandit Algorithm Allocation in MPI

Official source code, C++-verified CEC 2017 benchmark suite, and raw experimental data for the **Adaptive Heterogeneous Island Model (`AHIM`)** — an MPI-based heterogeneous multi-island metaheuristic framework with an online **rank-reward bandit allocator**.

## Overview

In parallel island-model metaheuristics, fixed homogeneous or static heterogeneous configurations allocate a rigid number of islands to each algorithm regardless of the problem landscape. This repository implements:

1. **Step-Based 32-Island Heterogeneous MPI Architecture (`island.py`, `migration.py`):**
   - Decouples candidate populations from metaheuristic operators so islands can switch algorithms mid-run without re-initializing solutions.
   - Four complementary stateless/resettable metaheuristics with equal per-iteration evaluation budgets ($N_{\text{pop}} = 100$ FE/iteration):
     - **ABC** (`ABC.py`): Artificial Bee Colony ($SN = N_{\text{pop}} = 100$ food sources, 50/50 employed–onlooker split per step, abandonment limit $L = 2D$)
     - **DE** (`DE.py`): Differential Evolution (`DE/rand/1/bin`, $F = 0.5$, $CR = 0.9$)
     - **TLBO** (`TLBO.py`): Teaching–Learning-Based Optimization (50/50 teacher–learner split per step)
     - **ARO** (`ARO.py`): Artificial Rabbits Optimization (global iteration schedule)
   - Unidirectional ring migration via deadlock-free `MPI.Sendrecv` every `MI = 50` iterations (`49` migrations over `2,500` iterations, `10%` migration rate, elitist acceptance, duplicate rejection).
2. **Online Rank-Reward Bandit Allocator (`learner.py`):**
   - Evaluates islands every `EPOCH = 100` iterations (`24` decision points over `2,500` iterations) using a scale-invariant two-component rank reward combining own-step relative improvement (excluding gains introduced by incoming migrants) and end-of-epoch best cost ($w = 0.5$).
   - Updates arm estimates once per epoch using arm-averaged rewards ($\alpha = 0.3$), converts annealed Boltzmann probabilities ($\tau: 0.20 \to 0.10$, step $0.01$) into integer quotas via deterministic largest-remainder rounding with minimum floor $n_{\min} = 2$, and reassigns islands with minimum churn.
   - Includes the matched random-reward control (**`AHIM-R`**) that preserves every allocation mechanic while replacing rewards with uniform random values $U[0, 1)$ per algorithm per epoch to isolate the contribution of online learning.

## Evaluated Models (12 Symmetric Configurations)

| Model | Full Name | Folder under `results/D*/` | Key CLI Flags (`main.py`) |
| :--- | :--- | :--- | :--- |
| **`AHIM`** | Adaptive Heterogeneous Island Model *(proposed)* | `04_AHIM/` | `--algs ABC,DE,TLBO,ARO --rate 10 --adapt-alg --learner bandit` |
| **`AHIM-R`** | AHIM with Random rewards *(control)* | `05_AHIM-R/` | `--algs ABC,DE,TLBO,ARO --rate 10 --adapt-alg --learner random` |
| **`HIM`** | (Fixed) Heterogeneous Island Model | `03_HIM/` | `--algs ABC,DE,TLBO,ARO --rate 10` |
| **`HIM-NM`** | HIM, No Migration | `03_HIM/` | `--algs ABC,DE,TLBO,ARO --rate 0` |
| **`ABC-M`, `DE-M`, `TLBO-M`, `ARO-M`** | Homogeneous, Migration (`10%`, `MI = 50`) | `02_homogeneous_M/` | `--algs <ALG> --rate 10` |
| **`ABC-NM`, `DE-NM`, `TLBO-NM`, `ARO-NM`** | Homogeneous, No Migration | `01_homogeneous_NM/` | `--algs <ALG> --rate 0` |

## Repository Structure

```text
.
├── config.py              # Central experiment & hyperparameter configuration
├── main.py                # MPI entry point and CLI interface
├── island.py              # Step-based island execution loop
├── migration.py           # Elitist duplicate-free ring migration & early stopping
├── learner.py             # Online rank-reward bandit allocator (AHIM & AHIM-R)
├── ABC.py                 # Step-based Artificial Bee Colony
├── DE.py                  # Step-based Differential Evolution (DE/rand/1/bin)
├── TLBO.py                # Step-based Teaching-Learning-Based Optimization
├── ARO.py                 # Step-based Artificial Rabbits Optimization
├── TestFunc.py            # CEC 2017 f1–f30 wrapper (E(x) = f_i(x) - 100*i)
├── analyze.py             # Reproduces Friedman, MWU, and paired Wilcoxon tables
├── scripts/
│   ├── run_truba.slurm         # SLURM batch script for 32-rank HPC reproduction
│   ├── generate_figures.py     # Reproduces Figures 1–4 (PDF, SVG, 300-dpi PNG)
│   └── generate_tables.py      # Reproduces per-function Median (IQR) tables (Tables 4–5)
├── cec2017/               # C++-verified CEC 2017 Python benchmark suite
├── results/
│   ├── D50/               # Untouched TRUBA raw outputs for all 12 models (D=50, 51 runs)
│   │   ├── 01_homogeneous_NM/
│   │   ├── 02_homogeneous_M/
│   │   ├── 03_HIM/
│   │   ├── 04_AHIM/
│   │   ├── 05_AHIM-R/
│   │   └── summary/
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

### 1. Run Proposed `AHIM` on CEC 2017 `f1` ($D = 50$, 32 MPI Islands)

```bash
mpirun -np 32 python main.py \
  --prob f1 --algs ABC,DE,TLBO,ARO \
  --rate 10 --interval 50 --placement random \
  --nvar 50 --npop 100 --maxit 2500 --repeat 51 --seed 42 \
  --adapt-alg --learner bandit
```

### 2. Run Matched Random-Reward Control (`AHIM-R`)

```bash
mpirun -np 32 python main.py \
  --prob f1 --algs ABC,DE,TLBO,ARO \
  --rate 10 --interval 50 --placement random \
  --nvar 50 --npop 100 --maxit 2500 --repeat 51 --seed 42 \
  --adapt-alg --learner random
```

### 3. Run Fixed Heterogeneous Island Model (`HIM`)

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

Untouched raw TRUBA experimental results for all **12 symmetric models** across all **29 CEC 2017 functions** (`f1`, `f3`–`f30`, 51 independent runs, `SEED = 42`) are included under `results/D50/` and `results/D100/`.

To recompute the exact 12-model Friedman mean ranks, per-function Mann–Whitney U (`+ / = / −`) counts, and 29-function paired Wilcoxon signed-rank $p$-values from the raw files:

```bash
python analyze.py results/D50
python analyze.py results/D100
```

To regenerate all four manuscript figures (`PDF`, `SVG`, `300 dpi PNG`) and the per-function Median (IQR) tables directly from the raw data:

```bash
python scripts/generate_figures.py --results results --outdir figures
python scripts/generate_tables.py --results results --outdir results
```

### Summary of Headline Results

| Dimension | 12-Model Friedman ($\chi^2$, $p$) | `AHIM` vs. `HIM` (MWU / Wilcoxon $p$) | `AHIM` vs. `AHIM-R` (MWU / Wilcoxon $p$) |
| :---: | :---: | :---: | :---: |
| **$D = 50$** | `AHIM` Rank `1.91` ($\chi^2 = 151.80$, $p = 6.40 \times 10^{-27}$) | `17 / 12 / 0` ($p = 1.94 \times 10^{-4}$) | `15 / 14 / 0` ($p = 1.70 \times 10^{-3}$) |
| **$D = 100$** | `AHIM` Rank `2.66` ($\chi^2 = 132.21$, $p = 6.21 \times 10^{-23}$) | `15 / 14 / 0` ($p = 2.76 \times 10^{-3}$) | `12 / 17 / 0` ($p = 2.03 \times 10^{-2}$) |

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

Numerical computations reported in this work were partially performed at TÜBİTAK ULAKBİM, High Performance and Grid Computing Center (TRUBA resources).
