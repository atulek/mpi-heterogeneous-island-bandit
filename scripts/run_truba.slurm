#!/bin/bash
#SBATCH -J island_bandit
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=2-12:00:00
#SBATCH --output=out_%x_%j.txt
#SBATCH --error=err_%x_%j.txt

# SLURM batch script to reproduce all 12 symmetric models reported in the paper
# (ABC/DE/TLBO/ARO-NM, ABC/DE/TLBO/ARO-M, HIM-NM, HIM, AHIM, and AHIM-R) on 32 MPI ranks.
#
# Environment variables:
#   NVAR   : Problem dimension (50 or 100; default: 50)
#   REPEAT : Independent runs (default: 51)
#   SEED   : Base seed (default: 42)
#   OUTDIR : Output directory (default: results/D${NVAR})
#   MODE   : all | hom_nm | hom_m | him | ahim | ahim_r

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

run_hom_nm() {
    local f="$1"
    for alg in ABC DE TLBO ARO; do
        mpirun -np $NP python main.py --prob "$f" --algs "$alg" --rate 0 $COMMON --outdir "$OUTDIR/01_homogeneous_NM"
    done
}

run_hom_m() {
    local f="$1"
    for alg in ABC DE TLBO ARO; do
        mpirun -np $NP python main.py --prob "$f" --algs "$alg" --rate 10 $COMMON --outdir "$OUTDIR/02_homogeneous_M"
    done
}

run_him() {
    local f="$1"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 0  $COMMON --outdir "$OUTDIR/03_HIM"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 10 $COMMON --outdir "$OUTDIR/03_HIM"
}

run_ahim() {
    local f="$1"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 10 $COMMON --adapt-alg --learner bandit --outdir "$OUTDIR/04_AHIM"
}

run_ahim_r() {
    local f="$1"
    mpirun -np $NP python main.py --prob "$f" --algs ABC,DE,TLBO,ARO --rate 10 $COMMON --adapt-alg --learner random --outdir "$OUTDIR/05_AHIM-R"
}

for f in $FUNCS; do
    case "$MODE" in
        all)
            run_hom_nm "$f"
            run_hom_m "$f"
            run_him "$f"
            run_ahim "$f"
            run_ahim_r "$f"
            ;;
        hom_nm) run_hom_nm "$f" ;;
        hom_m)  run_hom_m "$f" ;;
        him)    run_him "$f" ;;
        ahim)   run_ahim "$f" ;;
        ahim_r) run_ahim_r "$f" ;;
        *)
            echo "Unknown MODE: $MODE" >&2
            exit 1
            ;;
    esac
done
