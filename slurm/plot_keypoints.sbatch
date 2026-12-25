#!/bin/bash
#SBATCH --job-name=pose-plots
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=results/logs/keypoints-%j.out

# Submit from the project root. Create results/logs before submitting.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.20
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u scripts/plot_keypoints.py "$@"
