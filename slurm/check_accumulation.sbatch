#!/bin/bash
#SBATCH --job-name=estsl-accum
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=results/logs/accumulation-%j.out

# Submit from the project root and pass the Step 12B run folder as the only argument.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.20
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -B -u -m scripts.check_accumulation "$@"
