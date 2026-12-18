#!/usr/bin/env bash
#SBATCH --job-name=ci-rasp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# Site-specific partition, wall time, output file and account go on sbatch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-}" in
  rq2|round1|run|evaluate) exec ./lab "$@" ;;
  *) echo 'Expected rq2, round1, run or evaluate followed by approved phase arguments' >&2; exit 2 ;;
esac
