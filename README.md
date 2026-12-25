# Estonian Sign Language Translation (EstSL)

We study whether training on American Sign Language (ASL) helps a model translate Estonian Sign Language (EstSL) into English. Both datasets pair sequences of pose keypoints with English sentences.

This guide covers data preparation on the University of Tartu HPC (Rocket). Run the commands on Rocket. Keep datasets, logs and generated reports out of Git.

## 1. Set up the project

Clone the repository once. If you already have a copy, run `git pull --ff-only origin main` from the project folder and skip the clone command.

```bash
cd ~
git clone https://github.com/vanessaphtn/EstSL_project.git
```

Create the Python environment once. If you already have a `.venv` folder, skip the line that creates it.

```bash
cd ~/EstSL_project
module load python/3.10.20
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p results/logs dataset/verification data/processed/estsl
```

When you log in again, reuse the existing environment.

```bash
cd ~/EstSL_project
module load python/3.10.20
source .venv/bin/activate
```

## 2. Download the ASL keypoints

We use [How2Sign ASL Landmarks](https://huggingface.co/datasets/martinctl/how2sign-asl-landmarks). The keypoints and English sentences take about 12 GB. You do not need the videos.

Run all jobs from `~/EstSL_project`. Replace `ealloc_ati-1-tran` in the commands if you use a different Slurm account.

```bash
sbatch --account=ealloc_ati-1-tran slurm/download_asl.sbatch
```

Each job keeps running if you disconnect. Whenever you see `12345` below, replace it with the ID Slurm printed for that job.

```bash
JOB_ID=12345
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/asl-download-${JOB_ID}.out"
```

The log appears when the job starts. A successful download shows `COMPLETED` with exit code `0:0` and reports **35,176 examples in 2,534 keypoint files** under `data/raw/asl/`.

## 3. Upload the EstSL data

Get the prepared `EstSL_XY_WithFace` folder from the team. In the Rocket file manager, upload its **contents** to `~/EstSL_project/data/processed/estsl/`.

Open that folder on Rocket. You should see `features/` and six files directly inside it.

- `estsl_xy_manifest.csv`
- `checksums.json`
- `face53_mapping.csv`
- `face_audit.csv`
- `face_summary.json`
- `unisign18_proposed.csv`

Check that `features/` contains 242 NPZ files.

## 4. Check both datasets

Once the ASL download and EstSL upload are complete, run the checks.

```bash
sbatch --account=ealloc_ati-1-tran slurm/verify_keypoints.sbatch --samples 0
```

Check the log with the new job ID. The summary appears when both checks finish.

```bash
JOB_ID=12345
tail -n 20 "dataset/verification/check-${JOB_ID}.out"
cat "dataset/verification/${JOB_ID}/summary.txt"
```

The checks cover every frame. The option `--samples 0` skips the plots. Look for `Completed all requested structural checks.` and compare the clip counts below.

| Dataset | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| ASL | 31,088 | 1,739 | 2,349 | 35,176 |
| EstSL | 190 | 25 | 27 | 242 |

Some ASL clips lack facial keypoints. The report flags these clips for review and keeps them in the dataset.

## 5. Prepare ASL in the EstSL format

Run this job once. It creates `data/processed/asl/` and checks the saved clips against the raw ASL files. **Do not create the output folder yourself.** The job stops if it already exists.

```bash
sbatch --account=ealloc_ati-1-tran slurm/preprocess_asl.sbatch
```

Check the preprocessing job.

```bash
JOB_ID=12345
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/asl-preprocess-${JOB_ID}.out"
```

Wait for `COMPLETED` with exit code `0:0` and the log message `ASL PREPROCESSING AND VERIFICATION COMPLETE`. The final report is in `dataset/verification/<job-id>/summary.txt`.

### What the processed files contain

The job keeps every ASL clip, frame, English sentence and original split. Each dataset has a CSV manifest and one file per clip in `features/`.

| Field | Keypoints per frame | Coordinates |
|---|---|---|
| `features` | 33 pose, 21 left hand, 21 right hand | 150 values in x, y order |
| `face53_xy` | 53 additional facial points in How2Sign order | 53 pairs of x, y values |

The script interpolates gaps of up to five frames between two observations of the same point. It centers each frame between the shoulders and scales the coordinates by the clip's median shoulder width. Remaining gaps are stored as zeros. Use the saved masks to distinguish missing, interpolated and observed points.
