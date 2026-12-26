#!/bin/bash
#SBATCH --job-name=estsl-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=results/logs/train-%j.out

# Submit from the project root after creating results/logs.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.20
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
# Require an explicit action to avoid accidentally starting a full run.
case "${1:-}" in
    run|resume) python -B -u -m scripts.train "$@" ;;
    *) echo "Use run with training flags, or resume with an existing run folder."; exit 2 ;;
esac
