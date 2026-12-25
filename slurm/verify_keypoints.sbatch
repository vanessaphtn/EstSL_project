#!/bin/bash
#SBATCH --job-name=pose-check
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=dataset/verification/check-%j.out

# Submit from the project root after creating dataset/verification.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.20
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u scripts/verify_keypoints.py "$@"
