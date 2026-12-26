#!/bin/bash
#SBATCH --job-name=estsl-loader
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/loader-%j.out

# Submit from the project root after creating results/logs.
# This job checks data on the CPU. It does not train a model.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.20
source .venv/bin/activate

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u -m scripts.check_loader "$@"
