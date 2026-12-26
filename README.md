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

## 6. Visualize the processed keypoints

After Step 5 finishes, run the plotting job from `~/EstSL_project`.

```bash
sbatch --account=ealloc_ati-1-tran slurm/plot_keypoints.sbatch --samples 10 --seed 42
```

The job selects 10 training clips from each dataset. It uses one frame per clip with all 128 keypoints present before interpolation. Keep the same seed to repeat the selection.

Replace `12345` with the plotting job ID.

```bash
JOB_ID=12345
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/keypoints-${JOB_ID}.out"
```

Once the job shows `COMPLETED` with exit code `0:0`, check the image count.

```bash
find "results/keypoints/${JOB_ID}" -type f -name '*.png' | wc -l
```

With 10 clips per dataset, expect **81 PNG files**. Open `overview.png` in `results/keypoints/<job-id>/` to choose a sample. Then open the `ASL/` or `EstSL/` folder to compare four numbered images of the same frame.

| Keypoints | Before normalization | After normalization |
|---|---|---|
| 75 pose and hand points | `ASL_01_75_before.png` | `ASL_01_75_normalized.png` |
| 75 points plus 53 facial points | `ASL_01_128_before.png` | `ASL_01_128_normalized.png` |

The numbered close-ups are enlarged independently. To see the effect of normalization, compare the axes, shoulder midpoint and median shoulder width in the **Full pose** panel.

Use `samples.csv` to find the original clip and frame. Use `coordinates.csv` to compare each point's XY values before and after normalization. Frame and keypoint numbers start at zero.

## 7. Check the Uni-Sign keypoint mapping

After Step 5, run this check if you plan to use the Uni-Sign checkpoints. Keep the raw ASL files available. The job compares them with the processed ASL files and checks EstSL against its saved pose and face data. It leaves both datasets unchanged.

```bash
cd ~/EstSL_project
mkdir -p dataset/verification
sbatch --account=ealloc_ati-1-tran slurm/verify_unisign.sbatch
```

Replace `12345` with the job ID. Read the summary once the job finishes.

```bash
CHECK_JOB_ID=12345
sacct -j "$CHECK_JOB_ID" --format=JobID,State,Elapsed,ExitCode
cat "dataset/verification/unisign-${CHECK_JOB_ID}/summary.txt"
```

Look for `UNI-SIGN DATA CHECK COMPLETE`. Uni-Sign uses 9 body positions, 21 per hand and 18 facial positions. Our check found the following coverage.

| Dataset | Mapped positions | Mapped facial positions | Frames with all 69 positions usable |
|---|---:|---:|---:|
| EstSL | 69/69 | 18/18 | 57,110 of 57,110 |
| How2Sign ASL | 57/69 | 6/18 | 0 of 5,794,549 |

The EstSL facial mapping is approximate. The ASL keypoint files lack 12 of the proposed facial positions. The check measures coordinate availability. It does not estimate detector confidence or run the model.

The job writes `unisign_mapping.csv` beside the summary. Compare it with the project copy in `configs/`. No output means the tables match apart from possible line endings.

```bash
diff --strip-trailing-cr configs/unisign_mapping.csv \
    "dataset/verification/unisign-${CHECK_JOB_ID}/unisign_mapping.csv"
```

## 8. Download and verify the pretrained models

You can run this CPU job while Step 7 is running. The seven core checkpoints take about 9.8 GB. Keep `models/` out of Git.

```bash
cd ~/EstSL_project
mkdir -p results/logs
sbatch --account=ealloc_ati-1-tran slurm/download_models.sbatch --models core --workers 2
```

Replace `12345` with the model download job ID.

```bash
MODEL_JOB_ID=12345
sacct -j "$MODEL_JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 25 "results/logs/models-${MODEL_JOB_ID}.out"
du -sh models/*
```

Expect `COMPLETED` with exit code `0:0` and the message `MODEL DOWNLOAD AND VERIFICATION COMPLETE`. There are six folders because the two Uni-Sign checkpoints share one folder.

| Models | Location under `models/` |
|---|---|
| T5-small, T5-base, T5-large | `t5-small/`, `t5-base/`, `t5-large/` |
| T5 v1.1 base, mT5-base | `t5-v1_1-base/`, `mt5-base/` |
| Uni-Sign How2Sign | `unisign/how2sign_pose_only_slt.pth` |
| Uni-Sign OpenASL | `unisign/openasl_pose_only_slt.pth` |

The job verifies file checksums, loads the text model configurations and tokenizers offline, and checks selected Uni-Sign tensor shapes. It does not run translation or training. If the download is interrupted, resubmit the same command. Files that pass verification are reused.

## 9. Check the dataset loader

The loader reads the existing processed clips and prepares batches for T5 or mT5. It leaves the original files and splits unchanged. This check uses the CPU and a local tokenizer. It does not load model weights or start training.

Run the following command after preparing both datasets and downloading the models. It checks every training clip twice, once with 75 keypoints and once with 128. Use `--batches 2` instead of `--batches 0` for a quick check.

```bash
cd ~/EstSL_project
mkdir -p results/logs
sbatch --account=ealloc_ati-1-tran slurm/check_loader.sbatch --batch-size 128 --batches 0
```

Replace `12345` with the job ID.

```bash
LOADER_JOB_ID=12345
sacct -j "$LOADER_JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 25 "results/logs/loader-${LOADER_JOB_ID}.out"
```

After the job reports `COMPLETED` with exit code `0:0`, look for `DATA LOADER CHECK COMPLETE` and read the four rows in the report.

```bash
cat "results/loader/${LOADER_JOB_ID}/summary.csv"
```

| Training split | Clips per layout | Batches at size 128 | Clips longer than 128 frames |
|---|---:|---:|---:|
| ASL | 31,088 | 243 | 15,348 |
| EstSL | 190 | 2 | 177 |

### How the loader handles different lengths

A batch of 128 contains up to 128 clips. The last batch can be smaller. The frame limit applies to each clip independently.

- A 90-frame clip keeps all 90 frames. A 200-frame clip contributes 128 evenly spaced original frames when the limit is 128.
- Shorter sequences are padded to the longest sequence in that batch. The attention mask marks padded frames so T5 can ignore them. No extra signing motion is generated.
- Missing keypoints were handled during preprocessing. The loader keeps the observed, interpolated and usable point masks separate from the frame padding mask.
- The target limit includes the end token. Padded labels use `-100` so they do not contribute to the loss. Full reference sentences remain available for scoring.

### Settings you can change

Add these arguments after the Slurm filename.

| Argument | Default for the check | Other options |
|---|---|---|
| `--dataset` | `separate` | `asl`, `estsl` or `both`. The latter combines the selected split without oversampling. |
| `--split` | `train` | `val`, `test` or `all`. Each split is checked separately. |
| `--keypoints` | `75 128` | `75` gives 150 XY values. `128` adds 53 face points for 256 XY values. |
| `--batch-size` | `128` | Any positive number of clips |
| `--frame-stride` | `1` | `2` takes every second frame before applying the cap. |
| `--max-frames` | `128` | Maximum frames per clip after applying the stride |
| `--max-target-tokens` | `64` | Maximum target length including the end token |
| `--target-language` | `en` | `et` for EstSL only, or `native` for ASL to English and EstSL to Estonian |
| `--model` | `t5-v1_1-base` for English, `mt5-base` otherwise | Local tokenizer folder name, e.g. `t5-small`, `t5-base` or `t5-large` |
| `--pose-mode` | `real` | `zero` keeps the duration and zeros the coordinates. `shuffle-clips` pairs targets with poses from different sentences in the same dataset and split. |
| `--batches` | `2` | `0` reads every batch per dataset, split and layout. |
| `--seed` | `42` | Controls training order and mismatched pose pairs. |
| `--workers` | `0` | Extra data loading processes. Leave at zero for the first check. |

The default batch size follows [Uthus et al. (2023), Section 5.1](https://arxiv.org/abs/2306.15162). The default frame and token limits retain our interim settings. To compare with the paper's sequence settings, use `--frame-stride 2 --max-frames 256 --max-target-tokens 128`. Our XY representation and overflow handling are project choices. If a sequence still exceeds the frame cap after striding, the loader samples uniformly from the retained frames.

### Using the loader in Python

From the repository root with the virtual environment active, the following example reads one ASL training batch.

```python
from transformers import AutoTokenizer
from src.dataset import make_loader

tokenizer = AutoTokenizer.from_pretrained("models/t5-v1_1-base", local_files_only=True)
loader = make_loader(tokenizer, dataset="asl", split="train", keypoints=75, batch_size=128)
batch = next(iter(loader))
print(batch["pose"].shape, batch["attention_mask"].shape, batch["labels"].shape)
```

The Python function builds one loader at a time. Training examples are shuffled each epoch. Validation and test examples keep manifest order. The CPU check does not establish how many clips will fit in GPU memory during training.
