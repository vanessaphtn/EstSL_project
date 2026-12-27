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

## 10. Check the pose-to-text model

Run this CPU check after preparing the datasets and downloading the models. It loads a local pretrained text model, projects the pose frames and checks both the forward pass and text generation. It uses up to two training clips from each dataset and generates at most two new tokens per clip. It never updates weights or scores translation quality.

```bash
cd ~/EstSL_project
mkdir -p results/logs
ARCH_JOB_ID=$(sbatch --parsable --account=ealloc_ati-1-tran slurm/check_model.sbatch)
echo "$ARCH_JOB_ID"
```

Check progress with the following commands. If you have logged in again, set `ARCH_JOB_ID` to the job number printed above.

```bash
cd ~/EstSL_project
sacct -j "$ARCH_JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 25 "results/logs/model-${ARCH_JOB_ID}.out"
```

Expect `PASS asl`, `PASS estsl` and `MODEL ARCHITECTURE CHECK COMPLETE`, followed by Slurm status `COMPLETED` with exit code `0:0`. The two datasets can have different frame counts.

```bash
cat "results/model_check/${ARCH_JOB_ID}/config.json"
column -s, -t "results/model_check/${ARCH_JOB_ID}/parameters.csv"
column -s, -t "results/model_check/${ARCH_JOB_ID}/summary.csv"
```

### Default architecture and fine-tuning

Our baseline uses **75 keypoints** per frame (33 pose points and 21 points per hand). The 150 XY values pass through one linear layer into the 768-dimensional embedding space of T5 v1.1 Base. The projection has 115,200 parameters. The full model has 247,693,056 parameters, all trainable by default.

We follow [Uthus et al. (2023), Sections 4 and 5](https://arxiv.org/abs/2306.15162) in training a linear projection jointly with T5. Their input used 85 three-dimensional points. We use the shared XY layout for ASL and EstSL. We take every second frame, cap inputs at 256 frames and allow 128 target tokens. The configured batch size is 128 clips and the beam width is 5.

| Component | Starting weights for the first ASL training run | During training |
|---|---|---|
| Pose projection | New, Xavier uniform, no bias | Learn the mapping from poses to T5 inputs |
| T5 encoder and decoder | Pretrained text checkpoint | Fine-tune both |

Xavier uniform scales the initial weights using the input and output widths. Omitting the bias keeps an all-zero frame at zero immediately after this linear layer. These are project settings. The pretrained T5 weights are preserved at initialization. Step 10 only checks the model. Later EstSL fine-tuning should restore the trained ASL projection and T5 weights together.

For the facial keypoint comparison, use `--keypoints 128` to append 53 facial points. This changes the projection from 150 to 256 input values. The saved pose files stay unchanged. Use separate training runs with the same other settings. A projection trained on 75 points cannot directly accept 128 points.

Step 9's stand-alone loader check retains the interim settings. Step 10 uses `PoseConfig.loader()` to pass the new settings to the same loader. If a sequence still exceeds 256 frames after taking every second frame, the loader samples uniformly from the retained frames.

### Changing the model

Append options after `slurm/check_model.sbatch`. To list all flags, run `python -m scripts.check_model --help` from the project root with the virtual environment active.

| Option | Meaning |
|---|---|
| `--model` | `t5-v1_1-base` by default. Also supports `t5-small`, `t5-base`, `t5-large` and `mt5-base`. |
| `--keypoints` | `75` by default. Choose `128` to add facial points. Input width is twice this value. Output width comes from the model. |
| `--projection` | `linear` by default. For a multilayer perceptron (MLP), use `--projection mlp --hidden-dims 512 1024` for two hidden layers followed by an output layer. |
| `--activation`, `--dropout` | MLP hidden layers only. Choose `relu` (default), `gelu`, `silu` or `tanh`. Dropout defaults to zero. |
| `--normalization` | Projection layer normalization at `none` (default), `hidden`, `output` or `both`. Hidden normalization requires an MLP. |
| `--bias`, `--init` | Enable projection biases or choose `xavier-uniform` (default), `xavier-normal` or `pytorch`. Pretrained weights are preserved. |
| `--freeze-projection`, `--freeze-encoder`, `--freeze-decoder` | Independent switches. All are off by default. The projection starts with random weights in this check. |
| `--frame-stride`, `--max-frames`, `--max-target-tokens` | Defaults are 2, 256 and 128 respectively. |
| `--batch-size`, `--beams` | Defaults are 128 clips and 5 beams. The check limits the number of clips separately with `--check-size`. |
| `--dataset`, `--target-language` | Check `asl`, `estsl` or `separate` (both independently). Default targets are English. For Estonian use `--model mt5-base --dataset estsl --target-language et`. |

The encoder receives projected poses directly. Shared text embeddings therefore follow the decoder freeze flag. The parameter table counts shared weights once. Transformers may warn that it kept the vocabulary output weights separate for T5 v1.1 or mT5. The script checks this against the local checkpoint configuration.

### Files used in this step

| File | Purpose |
|---|---|
| `src/projection.py` | Builds the linear or MLP projection. |
| `src/pose_model.py` | Loads T5 or mT5 and connects it to the projection. |
| `scripts/check_model.py` | Imports that model and checks shapes, parameter counts, the forward pass and generation. |
| `slurm/check_model.sbatch` | Runs the check on Rocket. |

Uni-Sign requires a separate input adapter.

## 11. Check the evaluation code

Run this CPU check after Step 10. It checks the scoring code against known answers, then loads the local T5 v1.1 Base model with a newly initialized pose projection. It uses four validation clips per dataset and leaves the training and test splits untouched.

**Use these scores only to check the software.** The script performs no training and loads no fine-tuned pose checkpoint. Empty predictions, repeated translations and zero BLEU scores can occur.

### Submit the check on Rocket

Run the following from the project root. Use your own Slurm account if it differs.

```bash
cd ~/EstSL_project
module load python/3.10.20
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p results/logs

EVAL_JOB_ID=$(sbatch --parsable --account=ealloc_ati-1-tran slurm/check_evaluation.sbatch)
echo "$EVAL_JOB_ID"
```

Check progress with these commands. After reconnecting, set `EVAL_JOB_ID` to the number printed above.

```bash
sacct -j "$EVAL_JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/evaluation-${EVAL_JOB_ID}.out"
```

The default run should show the known-answer check, six dataset and pose checks, and `EVALUATION CHECK COMPLETE`. Confirm that Slurm reports `COMPLETED` with exit code `0:0`.

### Read the outputs

Each job writes a new folder under `results/evaluation_check/<job_id>/`.

| File | Contents |
|---|---|
| `config.json` | Model settings, check arguments, actual batch size and package versions |
| `scores.csv` | One row per dataset and pose condition, with six rows by default |
| `predictions.csv` | One row per clip and condition, with 24 rows by default. Includes the original reference, generated text, target ID and source pose ID |

```bash
EVAL_DIR="results/evaluation_check/${EVAL_JOB_ID}"
ls -lh "$EVAL_DIR"
cat "$EVAL_DIR/scores.csv"
```

Keep these outputs out of Git because they include reference sentences.

### What the check measures

- **Masked cross-entropy** uses the correct preceding target tokens. Padding labels (`-100`) are ignored. The end token counts. Lower values are better.
- **`cross_entropy`** gives every valid token equal weight across the entire sample. **`mean_clip_ce`** first averages over the tokens of each clip, then gives every clip equal weight, as in the interim validation runs.
- **BLEU-1 through BLEU-4, chrF and chrF++** compare generated translations with the full reference sentences. The decoder sees only the pose and its frame mask during generation. The script scores each dataset and condition separately across all its predictions, including empty ones. Higher values are better.
- **`shortened_targets`**, **`empty_predictions`** and **`unique_predictions`** help identify truncation, missing output and repeated translations.

Use `sacrebleu==2.6.0` for the same scoring settings as the interim evaluation. BLEU is cumulative through each order, case-sensitive, with 13a tokenization, exponential smoothing and fixed order. Both chrF variants use character orders up to six and beta 2. chrF++ also uses word orders up to two. The CSV records metric signatures.

### Change the check

Append flags after `slurm/check_evaluation.sbatch`. The model and projection flags from Step 10 also apply.

| Argument | Default | Meaning |
|---|---|---|
| `--dataset` | `separate` | Run both datasets independently, or choose `asl` or `estsl` |
| `--target-language` | `en` | Use `et` for EstSL alone or `native` for English ASL and Estonian EstSL. Both options require `--model mt5-base` |
| `--pose-mode` | `real zero shuffle-clips` | Select one or more conditions |
| `--check-size` | `4` | Maximum validation clips per dataset in manifest order |
| `--batch-size` | `128` | Capped at the check size for this CPU job |
| `--beams` | `5` | Set to `1` for greedy decoding |
| `--max-new-tokens` | `12` | Short generation limit for this software check only |
| `--max-target-tokens` | `128` | Label limit for loss. Full references are retained for text scoring |
| `--seed` | `42` | Controls the fresh projection and shuffled pairs |
| `--data-root`, `--models-dir` | `data/processed`, `models` | Local data and model folders |
| `--output-root` | `results/evaluation_check` | Parent folder for the job output |
| `--self-test-only` | Off | Run only the known-answer checks without loading weights or data |

The default input has 75 keypoints. The loader selects every second frame and caps each sequence at 256 frames. The check uses the same target IDs in all three conditions. **Real** uses the matching pose. **Zero** keeps the original duration and replaces the coordinates with zeros. **Shuffle-clips** uses another sentence's pose from the same dataset and validation split. The replacement can have a different length and can come from outside the four selected targets.

For an optional check with facial keypoints and greedy decoding, run

```bash
sbatch --account=ealloc_ati-1-tran slurm/check_evaluation.sbatch \
    --dataset estsl --keypoints 128 --pose-mode real --beams 1
```

To list every option, run `python -m scripts.check_evaluation --help` in the active environment.

### Reuse during training

`src/metrics.py` scores text. `src/evaluation.py` accepts a model, tokenizer and a loader built with `model.settings.loader()`. Call `evaluate(model, tokenizer, loader)` once per dataset. It uses the full supplied split and the model's generation settings unless explicitly limited, then restores the previous training mode. Use validation for checkpoint selection. Reserve the test split for final evaluation.

## 12. Plan, train and fine-tune

Everyone uses the same training code. Choose settings through arguments and give each run its own name. For a fair comparison, agree on the data splits, validation metric and decoding settings before starting. Change one experimental factor at a time. Keep the Git commit and the saved configuration with each result.

### 12A. Check the setup on the CPU

**Start here.** This job reads the training and validation manifests, builds the local model and optimizer, checks trainable parameters and calculates the budget. It does not update weights, generate translations or allocate a GPU.

```bash
cd ~/EstSL_project
mkdir -p results/logs
PLAN_JOB_ID=$(sbatch --parsable --account=ealloc_ati-1-tran slurm/check_training.sbatch)
echo "$PLAN_JOB_ID"
```

Use your own Slurm account if it differs. After reconnecting, set `PLAN_JOB_ID` to the number printed above.

```bash
sacct -j "$PLAN_JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/plan-${PLAN_JOB_ID}.out"
cat "results/training_check/${PLAN_JOB_ID}/config.json"
```

Look for `TRAINING PLAN CHECK COMPLETE`, Slurm status `COMPLETED` and exit code `0:0`. The current ASL training split has 31,088 clips. A batch of 128 gives 243 updates per epoch, including a final batch of 112. With four clips per forward pass, a full update takes 32 backward passes. The code weights each contribution by its count of valid target tokens, including in the shorter final batch.

[Uthus et al. (2023), Section 5.1](https://arxiv.org/abs/2306.15162) report T5 v1.1 Base, Adafactor, a learning rate of 0.001, batch size 128, 20,000 updates for How2Sign alone and five decoding beams. Our implementation uses Hugging Face Adafactor with external learning rates. The 75-point XY layout, micro-batch size, constant schedule, absence of warm-up and validation BLEU-4 checkpoint rule are project choices. We do not claim exact reproduction of T5X.

The plan accepts the same settings as a new run. For example, preview an EstSL configuration with a different projection without starting training.

```bash
sbatch --account=ealloc_ati-1-tran slurm/check_training.sbatch \
    --dataset estsl --epochs 3 --batch-size 8 \
    --projection mlp --hidden-dims 512 1024 --best-metric chrF
```

### 12B. Verify a short GPU run

**This command updates weights.** Use it when ready for a two-update software test. It uses a new folder and four validation targets. Keep the results separate from research runs.

```bash
CHECK_ID=$(sbatch --parsable --account=ealloc_ati-1-tran --time=00:20:00 \
    slurm/train.sbatch run --dataset asl --max-steps 2 \
    --batch-size 4 --micro-batch-size 2 --val-batch-size 2 \
    --eval-every 1 --val-limit 4 --max-new-tokens 12 --log-every 1 \
    --run-name "check_${USER}_$(date +%Y%m%d_%H%M%S)")
echo "$CHECK_ID"
```

```bash
sacct -j "$CHECK_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/train-${CHECK_ID}.out"
```

Expect two updates, two validation checks, a saved checkpoint and `TRAINING COMPLETE`. The log gives the run folder. Check both checkpoint files and two data rows in `training_history.csv`. GPU memory depends on sequence lengths and the model. Reduce `--micro-batch-size` or `--val-batch-size` if needed.

### 12C. Run independent experiments

These are examples for later experiments. Choose your own budgets and names. Each command submits a real GPU job. Wait for the ASL run to finish before using its checkpoint for transfer. Use the same architecture and keypoint count in both stages.

**Train on ASL.** The example uses a one-epoch budget. Omitting both budget flags starts the 20,000-update ASL schedule.

```bash
sbatch --account=ealloc_ati-1-tran slurm/train.sbatch run \
    --dataset asl --epochs 1 --run-name "${USER}_asl_75"
```

**Train on EstSL alone.** This starts with pretrained text weights and a new projection.

```bash
sbatch --account=ealloc_ati-1-tran slurm/train.sbatch run \
    --dataset estsl --epochs 3 --batch-size 8 --best-metric chrF \
    --run-name "${USER}_estsl_only"
```

**Transfer ASL to EstSL.** This restores the projection and language model together, then starts a fresh optimizer and schedule.

```bash
sbatch --account=ealloc_ati-1-tran slurm/train.sbatch run \
    --dataset estsl --epochs 3 --batch-size 8 --best-metric chrF \
    --init-from "results/${USER}_asl_75/checkpoints/best.pt" \
    --run-name "${USER}_estsl_transfer"
```

**Train jointly.** Both datasets are evaluated separately. In this example, EstSL validation chrF selects the checkpoint.

```bash
sbatch --account=ealloc_ati-1-tran slurm/train.sbatch run \
    --dataset both --epochs 1 --select-on estsl --best-metric chrF \
    --run-name "${USER}_joint"
```

**Resume an interrupted run.** Supply the original run folder. The trainer reads its saved settings and restores the latest weights, optimizer, update number, random states and validation history. Work since the last save is repeated. Resume requires the original datasets, model folder and compatible environment. Do not start a second job in a folder that another job is using.

```bash
sbatch --account=ealloc_ati-1-tran slurm/train.sbatch resume "results/${USER}_asl_75"
```

### Training arguments

Use the model, projection and freezing options from Step 10. Run `python -m scripts.train run --help` in the active environment for the complete list. Training always uses real poses. Validation uses matching poses and complete references. The test split stays out of checkpoint selection.

| Argument | Default and use |
|---|---|
| `--dataset` | `asl`, `estsl` or `both`. Default `asl` |
| `--target-language` | `en` for both datasets. Use `et` for EstSL alone or `native` for English ASL and Estonian EstSL. Both options require `--model mt5-base` |
| `--estsl-share` | Joint training uses every clip once by default. A fraction such as `0.1` assigns 10% of epoch draws to EstSL. Epoch length is fixed. Smaller sources may repeat and larger sources may be subsampled |
| `--init-from` | Optional Step 12 checkpoint. Match model, projection structure, activation, normalization, biases and keypoints. Freeze options can change |
| `--epochs`, `--max-steps` | Choose one. A step is one optimizer update. A new ASL-only run defaults to 20,000 updates. Set an explicit budget for all other runs |
| `--batch-size` | 128 clips per full optimizer update |
| `--micro-batch-size`, `--accumulation-steps` | Choose one. Default is up to 4 clips per forward pass. An explicit accumulation count must divide the full batch size |
| `--optimizer` | `adafactor` or `adamw`. Default `adafactor` |
| `--pose-lr`, `--t5-lr` | Both default to 0.001. Set separately as needed. Changing optimizer keeps these defaults |
| `--weight-decay`, `--gradient-clip` | Both default to 0. External gradient clipping applies to AdamW. Adafactor uses its internal update clipping |
| `--schedule`, `--warmup-steps` | `constant` or `linear` decay. Default constant with zero warm-up updates |
| `--precision`, `--gradient-checkpointing` | FP32 by default. Use `--precision bf16` for mixed precision training on supported hardware. Optional gradient checkpointing trades computation for memory. Validation runs in FP32 |
| `--eval-every` | 0 evaluates after each epoch. A positive integer evaluates every N updates. The final update is always evaluated |
| `--best-metric` | Maximize `BLEU-4` by default. Other choices are `BLEU-1`, `BLEU-2`, `BLEU-3`, `chrF`, `chrF++`, or minimize `cross_entropy` or `mean_clip_ce`. Ties keep the earlier checkpoint |
| `--select-on` | Choose the validation dataset. Joint runs default to `estsl` |
| `--patience` | 0 disables early stopping. Otherwise stop after this many consecutive validation checks without improvement |
| `--val-batch-size`, `--beams` | 4 validation clips per batch and 5 beams. Set `--beams 1` for greedy decoding |
| `--max-new-tokens`, `--val-limit` | Generation defaults to the target token cap. By default all validation clips are evaluated. Use a smaller validation limit only for software checks |
| `--save-every`, `--log-every` | Save at each validation and every 250 updates. Set `--save-every 0` for validation saves only. Log every 25 updates by default |
| `--seed`, `--workers` | Seed 42 and zero extra loader workers |
| `--models-dir`, `--data-root` | Defaults are `models` and `data/processed` |
| `--run-name`, `--device` | A new timestamped folder by default. Explicit names must be unused. Training defaults to `cuda`. Use `cpu` for local tests |

### Saved results

The Slurm output is in `results/logs/train-<job_id>.out`. Keep datasets, checkpoints and results outside Git. Save the command and Git revision with any results that you share.

| File under `results/<run_name>/` | Contents |
|---|---|
| `config.json` | Arguments, resolved budget, model settings, trainable counts, manifest hashes, versions and Git revision |
| `training.log` | Progress and validation summaries |
| `training_history.csv` | One row per validation dataset per check. Training loss is averaged over valid tokens since the previous check. Times cover that training interval and the entire validation check. Joint runs repeat those times on both rows. Peak GPU allocation is cumulative within a job |
| `checkpoints/best.pt` | Model and projection weights at the best validation check |
| `checkpoints/latest.pt` | Complete restart state at the most recent save |

The examples illustrate the commands. Equal epochs across different datasets can produce very different numbers of updates. Record each budget and agree on a comparison protocol before interpreting scores.

## 13. Evaluate a saved checkpoint

Use `scripts/evaluate.py` to restore the pose projection and T5 or mT5 weights from Step 12. It loads the saved model settings, including the 75- or 128-point layout, frame stride and frame cap. It does not update weights. It writes results to a new folder for each evaluation.

### 13A. Verify the Step 12B checkpoint

From the repository root, list the verification runs.

```bash
cd ~/EstSL_project
mkdir -p results/logs
ls -d results/check_*/checkpoints/best.pt
```

Set `RUN` to the actual training folder. Keep its `config.json`, `training_history.csv` and `checkpoints/best.pt` together. The local model and tokenizer from Step 8 must also be available. Change the Slurm account if needed.

```bash
RUN="results/REPLACE_WITH_YOUR_RUN_NAME"
EVAL_ID=$(sbatch --parsable --account=ealloc_ati-1-tran --time=00:20:00 \
    slurm/evaluate.sbatch --checkpoint "$RUN/checkpoints/best.pt" \
    --verify-history --pose-mode real zero shuffle-clips)
echo "$EVAL_ID"
```

The check repeats the validation settings used at the saved step. The short Step 12B job used four validation clips, batches of two, five beams and up to 12 generated tokens. All three conditions use the same reference IDs. Only the matching poses have historical scores to compare. The other two conditions verify that the controls run correctly.

Check progress once with the following commands. After reconnecting, set `EVAL_ID` to the job number printed above.

```bash
sacct -j "$EVAL_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 25 "results/logs/inference-${EVAL_ID}.out"
```

Look for `VALIDATION HISTORY MATCHED`, `INDEPENDENT EVALUATION COMPLETE` and Slurm status `COMPLETED` with exit code `0:0`. Then inspect the results.

```bash
OUT="results/evaluation/$EVAL_ID"
ls -lh "$OUT"
cat "$OUT/scores.csv"
head -n 5 "$OUT/predictions.csv"
```

For the four-clip check, expect three score rows and 12 prediction rows. This checks software reproducibility. Use a trained checkpoint and a complete split for research results.

### 13B. Evaluate a complete split later

Set `RUN` to the chosen experiment folder. Omitting `--verify-history` and `--limit` scores the entire requested split. The example uses matching ASL poses and explicitly sets the generation cap to 128 tokens.

```bash
sbatch --account=ealloc_ati-1-tran slurm/evaluate.sbatch \
    --checkpoint "$RUN/checkpoints/best.pt" \
    --dataset asl --split val --beams 5 --max-new-tokens 128
```

For EstSL, use `--dataset estsl`. Reserve `--split test` until the model and decoding settings have been chosen using validation. To compare pose conditions, append `--pose-mode real zero shuffle-clips`. A full comparison takes longer than one evaluation.

### 13C. Translate a single processed clip

Set `CLIP` to one prepared NPZ file. A reference sentence and manifest are unnecessary for this mode.

```bash
CLIP="data/processed/estsl/features/REPLACE_WITH_CLIP_ID.npz"
sbatch --account=ealloc_ati-1-tran slurm/evaluate.sbatch \
    --checkpoint "$RUN/checkpoints/best.pt" --pose-file "$CLIP"
```

The input must contain normalized `features` with 150 XY values per frame. A 128-point model also needs `face53_xy` and `face53_mp_ids` in the shared order. This command saves a prediction without computing scores.

### Options

| Argument | Meaning |
|---|---|
| `--checkpoint` | Required path to Step 12 `best.pt` or `latest.pt`. The latter can contain an intermediate step without validation |
| `--verify-history` | Reproduce the original validation row at the checkpoint step. Requires the original run folder and the same dataset manifest. Omit decoding, language, batch size and limit overrides |
| `--dataset` | `asl`, `estsl` or `both`. Defaults to the checkpoint selection dataset. Combined evaluations produce separate scores |
| `--split` | `val` by default, or `test` for final evaluation |
| `--pose-mode` | `real` by default. Also accepts `zero` and `shuffle-clips` together or separately |
| `--target-language` | Reference language, inherited from training. Choose `en`, `et` for EstSL, or `native`. This changes which references are scored and does not instruct the decoder to switch languages |
| `--limit` | First N target clips in manifest order per dataset. Omit for all clips during ordinary evaluation |
| `--batch-size` | Defaults to the saved validation batch size, or 4 if unavailable. Reduce it to lower memory use |
| `--beams`, `--max-new-tokens` | Defaults to saved decoding settings. A standalone checkpoint without the run configuration falls back to its target token cap. One beam selects greedy decoding |
| `--seed`, `--workers` | Shuffled-pose seed from the run or 42. Data loading uses zero extra workers by default |
| `--data-root`, `--models-dir` | Defaults are the current project's `data/processed` and `models` folders |
| `--device`, `--run-name` | Slurm uses `cuda`. Choose `cpu` for a local check. A unique name overrides the job ID or local timestamp |
| `--pose-file` | One processed NPZ. Use without dataset, split, language, pose mode, batch size, limit or verification arguments |

### Output

The Slurm log is in `results/logs/inference-<job_id>.out`. Outputs are in `results/evaluation/<job_id_or_run_name>/`. Existing evaluation folders are protected against overwriting.

| File | Contents |
|---|---|
| `config.json` | Checkpoint path and step, model settings, evaluation options, manifest hashes and software versions |
| `predictions.csv` | Generated sentences. Dataset evaluation also includes the full references and source pose IDs |
| `scores.csv` | Dataset evaluation only. Includes both cross-entropy averages, BLEU-1 through BLEU-4, chrF, chrF++ and metric signatures |
| `history_check.csv` | Verification only. Compares saved and recomputed fields and marks any mismatches |

History verification compares aggregate scores and counts. Step 12 did not store the original generated sentences. If a comparison fails, inspect the failed fields before drawing conclusions. Keep all data, predictions and checkpoints outside Git.
