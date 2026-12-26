#!/bin/bash
#SBATCH --job-name=estsl-models
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=results/logs/models-%j.out

# Submit from the project root after creating results/logs.
# Extra arguments after the filename go to download_models.py.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.20
source .venv/bin/activate

unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=30
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -u scripts/download_models.py "$@"
