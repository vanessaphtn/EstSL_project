#!/bin/bash
#SBATCH --job-name=asl-preprocess
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=results/logs/asl-preprocess-%j.out

# Submit from the project root after running mkdir -p results/logs.
# Reuse the EstSL preparation code and verify every saved ASL clip independently.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.20
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

raw=data/raw/asl
out=data/processed/asl
report="dataset/verification/${SLURM_JOB_ID}"
for path in scripts/add_face_keypoints.py scripts/verify_keypoints.py \
            "$raw/metadata.parquet" "$raw/preprocessing_config.json"; do
    if [[ ! -f "$path" ]]; then
        echo "Missing required file: $path" >&2
        exit 1
    fi
done

# An existing dataset should never be overwritten by a second submission.
if [[ -e "$out" || -L "$out" ]]; then
    echo "Keeping $out unchanged. This job requires a new output directory." >&2
    exit 1
fi

echo "Preparing all ASL clips with the original splits and English references."
python -B -u scripts/add_face_keypoints.py --dataset asl --raw "$raw" --output "$out"

# Compare the saved arrays, point order, masks and labels with the raw shards.
# This creates a separate report and leaves the original audit untouched.
echo "Checking saved clips against the raw ASL dataset."
python -B -u scripts/verify_keypoints.py --datasets ASL --asl "$raw" \
    --asl-processed "$out" --samples 0 --output "$report"

echo "ASL PREPROCESSING AND VERIFICATION COMPLETE"
echo "Dataset: $out"
echo "Report: $report/summary.txt"
