#!/bin/bash
#SBATCH -J island_bandit
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=2-12:00:00
#SBATCH --output=out_%x_%j.txt
#SBATCH --error=err_%x_%j.txt

# SLURM batch script to reproduce all 12 symmetric models reported in the paper
# (8 homogeneous, 2 fixed hybrids, A_bandit, and A_random) on 32 MPI ranks.
#
# Environment variables:
#   NVAR   : Problem dimension (50 or 100; default: 50)
#   REPEAT : Independent runs (default: 51)
#   SEED   : Base seed (default: 42)
#   OUTDIR : Output directory (default: results/D${NVAR})
#   MODE   : all | hom_no_mig | hom_mig | fixed_hybrid | bandit | random

set -e

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

ALL_FUNCS="f1 f3 f4 f5 f6 f7 f8 f9 f10 f11 f12 f13 f14 f15 f16 f17 f18 f19 f20 f21 f22 f23 f24 f25 f26 f27 f28 f29 f30"
FUNCS="${1:-$ALL_FUNCS}"
NVAR="${NVAR:-50}"
REPEAT="${REPEAT:-51}"
SEED="${SEED:-42}"
OUTDIR="${OUTDIR:-results/D${NVAR}}"
MODE="${MODE:-all}"
NP=32

COMMON="--interval 50 --placement random --nvar $NVAR --npop 100 --maxit 2500 --repeat $REPEAT --seed $SEED"

run_hom_no_mig() {
    local f="$1"
    for alg in ABC DE TLBO ARO; do
        mpirun -np $NP python main.py --prob "$f" --algs "$alg" --rate 0 $COMMON --outdir "$OUTDIR/01_homogeneous_no_mig"
    done
}

run_hom_mig() {
    local f="$1"
    for alg in ABC DE TLBO ARO; do
        mpirun -np $NP python main.py --prob "$f" --algs "$alg" --rate 10 $COMMON --outdir "$OUTDIR/02_homogeneous_mig"
    done
}

run_fixed_hybrid() {
    local f="$1"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 0  $COMMON --outdir "$OUTDIR/03_fixed_hybrid"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 10 $COMMON --outdir "$OUTDIR/03_fixed_hybrid"
}

run_bandit() {
    local f="$1"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 10 $COMMON --adapt-alg --learner bandit --outdir "$OUTDIR/04_adaptive_bandit"
}

run_random() {
    local f="$1"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 10 $COMMON --adapt-alg --learner random --outdir "$OUTDIR/05_random_control"
}

for f in $FUNCS; do
    case "$MODE" in
        all)
            run_hom_no_mig "$f"
            run_hom_mig "$f"
            run_fixed_hybrid "$f"
            run_bandit "$f"
            run_random "$f"
            ;;
        hom_no_mig)   run_hom_no_mig "$f" ;;
        hom_mig)      run_hom_mig "$f" ;;
        fixed_hybrid) run_fixed_hybrid "$f" ;;
        bandit)       run_bandit "$f" ;;
        random)       run_random "$f" ;;
        *)
            echo "Unknown MODE: $MODE" >&2
            exit 1
            ;;
    esac
done
