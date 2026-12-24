#!/bin/bash
#SBATCH --job-name=asl-download
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/asl-download-%j.out

# Submit from the project root after creating results/logs.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.10.20
source .venv/bin/activate

# Allow Hugging Face downloads even if the login shell was in offline mode.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HF_HUB_DOWNLOAD_TIMEOUT=60

echo "Starting How2Sign download on $(hostname)"
python -u scripts/download_asl.py
