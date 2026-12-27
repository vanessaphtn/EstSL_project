# Estonian Sign Language Translation

We study whether training on American Sign Language (ASL) improves translation from Estonian Sign Language (EstSL) into English. The model projects pose keypoints into the input space of a pretrained T5 encoder. The decoder generates a sentence.

**New to the project?** Choose your [team track](#team-tracks). Complete [setup](#setup) and [data preparation](#data-preparation) once on the University of Tartu Rocket cluster. Then [preview a run](#preview-a-run) before requesting a GPU.

**Already set up?** [Train or fine-tune](#train-or-fine-tune) · [Resume](#resume-training) · [Evaluate](#evaluate-a-checkpoint) · [Arguments](#argument-reference) · [Optional checks](#optional-checks) · [Team tracks](#team-tracks)

## Setup

### First login

Clone the repository into your home directory. If you already have a clone, skip this command.

```bash
cd ~
git clone https://github.com/vanessaphtn/EstSL_project.git
```

Create the virtual environment once. Run every job from the repository root.

```bash
cd ~/EstSL_project
module load python/3.10.20
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
mkdir -p results/logs dataset/verification data/processed data/archives
ACCOUNT=ealloc_ati-1-tran
```

If you already have the project environment, run the folder creation command above once to add `data/archives/`. Use your own Slurm allocation if it differs. Set `ACCOUNT` again after each login. The training scripts request one 40 GB NVIDIA A100. Allow about 17 GB for both archives and their extracted datasets, plus space for the environment, models and checkpoints. Keep the environment, data, models, verification reports, predictions and results out of Git.

### Later logins

```bash
cd ~/EstSL_project
module load python/3.10.20
source .venv/bin/activate
ACCOUNT=ealloc_ati-1-tran
```

The Slurm scripts activate the project environment for each job. To update a clean checkout between experiments, run `git pull --ff-only origin main`. If requirements changed, rerun `python -m pip install -r requirements.txt`. Keep the same code and package versions while resuming a run.

### Check a Slurm job

Commands below save the submitted job number in `JOB`. Record it before disconnecting. Slurm continues running after logout. To check a previous job, set `JOB` to its number first.

```bash
sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode
```

Wait for **COMPLETED** with exit code **0:0** before using that job's output. Logs appear when the job starts. Each `tail -n` command below prints the latest lines once and returns to the shell.

## Data preparation

### 1. Upload the prepared datasets

**Already have the processed folders on Rocket?** Skip to the verification commands below. You only need to install each dataset once.

1. Open the [team folder on Google Drive](https://drive.google.com/drive/folders/1lyjY4l9nVcy0_1G7wqCbdS2eDGp9yiNw) on your laptop. Download each required file separately and keep its original name.
   - Everyone needs `estsl.tar.gz` (about 409 MB).
   - Members 1 and 2 also need `asl.tar.gz` (about 7.15 GB).
2. In the Rocket file manager, open `EstSL_project/data/archives/` in your home directory. Click **Upload** and choose the downloaded files. Wait for the upload to finish.

Both archives already contain the processed keypoints, translations and dataset splits. Skip raw downloads and preprocessing.

### 2. Extract and verify on Rocket

Run the following commands directly in the Rocket terminal with the project environment active. Each extraction uses a new folder under `data/archives/`, finds the folder containing the manifest and moves it into place. Skip extraction for any dataset already installed.

**EstSL for everyone**

```bash
cd ~/EstSL_project
mkdir data/archives/estsl &&
tar -xzf data/archives/estsl.tar.gz -C data/archives/estsl &&
folder=$(find data/archives/estsl -type f -name estsl_xy_manifest.csv -printf '%h\n') &&
mv -Tn "$folder" data/processed/estsl
```

**ASL for members 1 and 2**

```bash
cd ~/EstSL_project
mkdir data/archives/asl &&
tar -xzf data/archives/asl.tar.gz -C data/archives/asl &&
folder=$(find data/archives/asl -type f -name asl_xy_manifest.csv -printf '%h\n') &&
mv -Tn "$folder" data/processed/asl
```

**Verify the uploaded files** from the project root. Member 3 only needs the first command. These checks read the files without changing them.

```bash
python scripts/add_face_keypoints.py --verify data/processed/estsl
python scripts/add_face_keypoints.py --verify data/processed/asl
```

Expect `VERIFIED 242 clips` for EstSL and `VERIFIED 35,176 clips` for ASL. If a check fails, confirm that the manifest, `checksums.json` and `features/` are directly inside the corresponding dataset folder.

**If you already extracted EstSL on your laptop**, you can skip its archive upload and extraction. In Rocket, create `data/processed/estsl/` and upload the entire `features/` folder and all six accompanying files there. Check that the manifest is at `data/processed/estsl/estsl_xy_manifest.csv`. Then run the EstSL verification command above.

| Dataset | Train | Validation | Test | Total clips |
|---|---:|---:|---:|---:|
| [How2Sign ASL Landmarks](https://huggingface.co/datasets/martinctl/how2sign-asl-landmarks) | 31,088 | 1,739 | 2,349 | 35,176 |
| EstSL | 190 | 25 | 27 | 242 |

EstSL contains 171 distinct sentences. Recordings of the same sentence stay in the same split. The ASL archive uses dataset revision `b542692e3102e7565800216c494a23c4a11551da`.

<details>
<summary>How the pose sequences are prepared</summary>

Each dataset has a manifest and one NPZ file per clip. The default input has 33 pose points, 21 left-hand points and 21 right-hand points in that order. The `features` array contains 150 XY values per frame. With `--keypoints 128` the loader appends `face53_xy` in the shared order to give 256 values.

Preprocessing fills gaps of up to five frames between observations, centers each frame at the shoulder midpoint and scales by the clip's median shoulder width. Remaining missing coordinates are zero-filled. Some ASL frames lack all 53 additional facial points. The saved masks distinguish point availability from frame padding.

Training takes every second frame and uniformly selects up to 256 retained frames if needed. The loader pads shorter sequences within a batch and masks the padded frames. This preserves the original files. The standalone loader check has different defaults, so the optional command below specifies the training limits.

</details>

### 3. Get the pretrained model

All three tracks start with T5 v1.1 Base. Run this command once from the project root in the active environment with internet access.

```bash
python scripts/download_models.py --models t5-v1_1-base
```

For the Estonian output experiment, repeat with `--models mt5-base`. To get all seven project checkpoints up to T5 Large, use `--models core`. Look for `MODEL DOWNLOAD AND VERIFICATION COMPLETE`.

If Rocket cannot reach Hugging Face, run the same command in a laptop checkout with the project dependencies installed. Upload the resulting model folder to `~/EstSL_project/models/` on Rocket. Check the uploaded model with `python scripts/download_models.py --models t5-v1_1-base --verify-only`, substituting the model name if needed.

## Preview a run

This CPU job checks the architecture, split counts, trainable parameters and training budget without updating weights. It accepts the same options as a new training run. **For track 3, replace `--dataset both` with `--dataset estsl` in the preview below.**

```bash
JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/check_training.sbatch \
    --dataset both --target-language en --epochs 1 --batch-size 8 \
    --select-on estsl --best-metric chrF)
echo "$JOB"
```

```bash
tail -n 20 "results/logs/plan-$JOB.out"
cat "results/training_check/$JOB/config.json"
```

Expect `TRAINING PLAN CHECK COMPLETE`. An EstSL-only preview should show 190 training clips and 25 validation clips. **Joint training uses each training clip exactly once per complete epoch.** With batch size 8, the verified plan has 31,278 distinct clips, 3,910 updates and six clips in the last batch. The combined training order is shuffled each epoch. Validation remains separate.

## Train or fine-tune

For EstSL alone use B. For sequential transfer run A followed by C. For joint training use D. Each command submits a real GPU job. The budgets below are examples. Agree on the budget, seeds, checkpoint metric and decoding settings before comparing runs. One epoch requires different numbers of updates for each dataset.

Each job writes a separate folder. Save its name and job ID. Set `RUN` to the experiment you want to inspect if you launch more than one job.

The English baseline uses [T5 v1.1 Base](https://huggingface.co/google/t5-v1_1-base) and a trainable linear projection from 150 to 768 dimensions. The approach draws on [Uthus et al. (2023)](https://arxiv.org/abs/2306.15162). The shared XY layout and the checkpoint selection rules are project choices. We use How2Sign for ASL training. The pipeline does not require YouTube-ASL.

### A. Train on ASL

Use this run as the source for transfer. For a projection ablation, apply the same projection flags to both A and C and give each variant its own run name. Set `ASL_RUN` to its original name again if you reconnect.

```bash
ASL_RUN="asl_75_${USER}_$(date +%Y%m%d_%H%M%S)"
JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/train.sbatch run \
    --dataset asl --target-language en --epochs 1 \
    --batch-size 128 --micro-batch-size 4 --best-metric BLEU-4 \
    --run-name "$ASL_RUN")
echo "Job $JOB   results/$ASL_RUN"
```

### B. Train on EstSL alone

This baseline starts with pretrained text weights and a new projection. For the two mT5 comparisons at the end of the guide, change the run name for each job and replace `--target-language en` with the indicated model and target flags.

```bash
RUN="estsl_only_${USER}_$(date +%Y%m%d_%H%M%S)"
JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/train.sbatch run \
    --dataset estsl --target-language en --epochs 3 --batch-size 8 \
    --pose-lr 1e-5 --t5-lr 1e-5 --best-metric chrF --run-name "$RUN")
echo "Job $JOB   results/$RUN"
```

### C. Fine-tune the ASL checkpoint on EstSL

Wait for A to finish. Use the matching model, projection settings and keypoint count. `--init-from` loads the trained projection and text model together. The new run starts a fresh optimizer and schedule.

```bash
RUN="estsl_transfer_${USER}_$(date +%Y%m%d_%H%M%S)"
SOURCE="results/$ASL_RUN/checkpoints/best.pt"
if test -f "$SOURCE"; then
    JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/train.sbatch run \
        --dataset estsl --target-language en --epochs 3 --batch-size 8 \
        --pose-lr 1e-5 --t5-lr 1e-5 --best-metric chrF \
        --init-from "$SOURCE" --run-name "$RUN")
    echo "Job $JOB   results/$RUN"
else
    echo "Check ASL_RUN. Missing $SOURCE"
fi
```

### D. Train jointly on ASL and EstSL

This is the standard combined baseline. Use `--dataset both` and **omit `--estsl-share`**. Every complete epoch includes all 31,088 ASL clips and all 190 EstSL clips once each. Both use English targets. EstSL validation chrF selects the best checkpoint.

```bash
RUN="joint_75_${USER}_$(date +%Y%m%d_%H%M%S)"
JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/train.sbatch run \
    --dataset both --target-language en --epochs 3 --batch-size 8 \
    --pose-lr 1e-5 --t5-lr 1e-5 --select-on estsl \
    --best-metric chrF --run-name "$RUN")
echo "Job $JOB   results/$RUN"
```

## Monitor a run

Use the job number and run name printed by the command you chose. For A, set `RUN="$ASL_RUN"` before using the examples below. After reconnecting, restore `JOB` and `RUN` with the saved number and folder name. Include only the name in `RUN`, without the `results/` prefix.

```bash
sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode
tail -n 25 "results/logs/train-$JOB.out"
```

If the GPU runs out of memory, reduce `--micro-batch-size` for training or `--val-batch-size` for validation. A changed configuration needs a new run name.

The history and best checkpoint appear after the first validation. If you omitted `--run-name`, use the timestamped folder printed in the log.

```bash
ls -lh "results/$RUN/checkpoints/"
tail -n 5 "results/$RUN/training_history.csv"
```

| File inside `results/<run-name>/` | What it records |
|---|---|
| `config.json` | Arguments, model dimensions, training budget, trainable counts, manifest hashes, package versions and Git commit |
| `training.log` | Training progress, validation results and checkpoint saves |
| `training_history.csv` | One row per validation dataset per check. Training loss and elapsed times cover the interval since the last check |
| `checkpoints/best.pt` | Projection and text weights from the best validation check. An exact tie keeps the earlier step |
| `checkpoints/latest.pt` | Most recent saved training state, including the optimizer, counters, history and random states |

Joint runs repeat the same training loss and timings in both validation rows. Count those values once per `global_step`. With validation every epoch, `train_time_seconds` and `validation_time_seconds` report the corresponding intervals. Checkpoint writes and job setup add to Slurm wall time.

## Resume training

Use this only after the previous job has stopped and `latest.pt` exists. Supply the original run folder. The trainer restores the saved arguments and continues toward the original budget. Updates after the last save are repeated. A completed run exits without adding steps.

```bash
JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/train.sbatch resume "results/$RUN")
echo "$JOB"
```

To start a new budget or change the learning rate, use `run --init-from` with a checkpoint and a new run name. That starts a new optimizer. Never run two writers against the same folder.

## Evaluate a checkpoint

Choose a completed run and set `RUN` to its folder name. For a joint or EstSL run, the following command scores the full EstSL validation split with matching poses. For an ASL run, switch to `--dataset asl`. For both validation sets, use `--dataset both`.

```bash
EVAL_JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/evaluate.sbatch \
    --checkpoint "results/$RUN/checkpoints/best.pt" \
    --dataset estsl --split val --pose-mode real \
    --beams 5 --max-new-tokens 128)
echo "$EVAL_JOB"
```

```bash
sacct -j "$EVAL_JOB" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/inference-$EVAL_JOB.out"
OUT="results/evaluation/$EVAL_JOB"
cat "$OUT/scores.csv"
head -n 5 "$OUT/predictions.csv"
```

Keep the pretrained model and tokenizer in `models/` and the run files together. The evaluator restores the saved architecture and writes a new `config.json`, `scores.csv` and `predictions.csv`. Predictions include the target ID, source pose ID, full reference and generated sentence. Keep these files private. When you use `--run-name` for evaluation, replace the job number in the output path with that name.

- **Checkpoint selection.** Use validation to choose the model and decoding settings. Reserve `--split test` for the final evaluation. Use the same checkpoint and decoding settings for all pose conditions.
- **Loss.** Under teacher forcing the decoder receives the correct preceding tokens. `cross_entropy` weights each valid target token equally. `mean_clip_ce` gives each clip equal weight. Padding labels are ignored. Lower is better.
- **Translation quality.** BLEU-1 through BLEU-4, chrF and chrF++ score generated sentences against full references. Higher is better. Report the split, example count, decoding settings and SacreBLEU signatures. Check `shortened_targets`, `empty_predictions` and `unique_predictions` for truncation and repeated output.

### Check whether the model uses the pose

These controls run during independent evaluation only. They leave the trained weights, saved data and training procedure unchanged. Each condition scores the same reference sentences. Compare real poses with each control using the same checkpoint and decoding settings.

| Mode | What the model receives |
|---|---|
| `real` | The matching pose sequence in its original order |
| `shuffle-clips` | An intact clip for a different sentence from the same dataset and split. Its length may differ. |
| `shuffle-frames` | The same clip with its sampled frames randomly reordered before padding. A single frame stays unchanged. |
| `mask` | Both coordinates of the chosen keypoints set to zero in every sampled frame of the clip |
| `zero` | All pose coordinates set to zero, retaining the sampled length of each clip |

Use the following command for the full EstSL validation split. Set `RUN` to your training folder name first.

```bash
EVAL_JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/evaluate.sbatch \
    --checkpoint "results/$RUN/checkpoints/best.pt" \
    --dataset estsl --split val --seed 42 \
    --pose-mode real shuffle-clips shuffle-frames mask zero \
    --mask-percent 25 50 75 90)
echo "Job $EVAL_JOB   results/evaluation/$EVAL_JOB"
```

Each percentage gets its own pass. This example produces eight score rows and 200 predictions for 25 clips. Without `--limit`, validation covers 25 EstSL or 1,739 ASL clips. Run `--split test` separately after model selection for 27 EstSL or 2,349 ASL clips. For large runs, split the conditions across jobs if needed.

The evaluator restores the checkpoint's frame stride, frame cap and keypoint count. A stride of 2 takes frames 0, 2, 4 and so on. It applies the frame cap once. The frame shuffle and masks use those same frames.

Masking selects a random subset per clip, held constant across its frames. At the same seed, higher percentages include the lower percentages' keypoints. The count is rounded to the nearest whole point with halves rounded up. At 50%, this selects 38 of 75 or 64 of 128. Positions already missing can be selected. The CSV columns `mask_percent`, `masked_keypoints` and `seed` record the requested percentage, selected count and seed. Change `--seed` to repeat the controls with a different random selection.

<details>
<summary>Verify the controls on Rocket with a saved checkpoint</summary>

Set `RUN` to an EstSL or joint run that has its original configuration, training history and checkpoint. For an ASL-only run use `--dataset asl`. The check reproduces the saved validation settings, including any original validation limit.

```bash
CHECK_JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/evaluate.sbatch \
    --checkpoint "results/$RUN/checkpoints/best.pt" \
    --dataset estsl --verify-history --seed 42 \
    --pose-mode real zero shuffle-clips shuffle-frames mask \
    --mask-percent 0 25 50 75 90 100)
echo "$CHECK_JOB"
```

After the job finishes, check the following output.

```bash
sacct -j "$CHECK_JOB" --format=JobID,State,Elapsed,ExitCode
tail -n 30 "results/logs/inference-$CHECK_JOB.out"
```

Look for two `PASS` lines confirming 0% matches real and 100% matches zero, followed by `VALIDATION HISTORY MATCHED` and `INDEPENDENT EVALUATION COMPLETE`. This check intentionally repeats the two endpoints. For routine evaluation use the shorter list above.

</details>

<details>
<summary>Final EstSL test evaluation after model selection</summary>

Use the checkpoint selected on validation. The example uses five beams and a limit of 128 generated tokens. Match the settings chosen on validation. Omit `--limit` to score all 27 EstSL test clips.

```bash
EVAL_JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/evaluate.sbatch \
    --checkpoint "results/$RUN/checkpoints/best.pt" \
    --dataset estsl --split test --pose-mode real \
    --beams 5 --max-new-tokens 128)
echo "Job $EVAL_JOB   results/evaluation/$EVAL_JOB"
```

</details>

### Translate one processed clip

This example selects the first EstSL training clip. Replace `CLIP` with another prepared NPZ path if needed. No reference sentence is required for inference. A 128-point model also needs the shared facial array and its point IDs.

```bash
CLIP=$(python - <<'PY'
import csv
from pathlib import Path
folder = Path("data/processed/estsl")
with (folder / "estsl_xy_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
    row = next(r for r in csv.DictReader(stream) if r["split"] == "train")
print(folder / row["feature_file"])
PY
)
EVAL_JOB=$(sbatch --parsable --account="$ACCOUNT" slurm/evaluate.sbatch \
    --checkpoint "results/$RUN/checkpoints/best.pt" --pose-file "$CLIP")
echo "Prediction saved after completion in results/evaluation/$EVAL_JOB/predictions.csv"
```

## Argument reference

Put Slurm options such as `--account` and `--time` before the sbatch filename. Training arguments follow `slurm/train.sbatch run`. Evaluation arguments follow `slurm/evaluate.sbatch`. The following help commands run in the activated environment.

```bash
python -m scripts.train run --help
python -m scripts.train resume --help
python -m scripts.evaluate --help
```

<details>
<summary>Training data, model and projection</summary>

| Argument | Default | How to change it |
|---|---|---|
| `--dataset` | `asl` | `estsl` or `both` |
| `--target-language` | `en` | With `mt5-base` use `et` for EstSL alone or `native` for English ASL and Estonian EstSL. This selects reference text without adding a language prompt |
| `--estsl-share` | Unset | Joint runs only. Optional resampling fraction strictly between 0 and 1. For example, `0.5` draws 15,639 examples per dataset per epoch. This repeats EstSL clips and skips some ASL clips. Omit for natural proportions |
| `--model` | `t5-v1_1-base` | `t5-small`, `t5-base`, `t5-large` or `mt5-base` |
| `--keypoints` | `75` | `128` adds 53 facial points. Changing input width needs a matching projection |
| `--frame-stride`, `--max-frames` | `2`, `256` | Keep every Nth frame, then apply the frame cap |
| `--max-target-tokens` | `128` | Label cap including the end token. Text metrics use full references |
| `--projection`, `--hidden-dims` | `linear`, no hidden layers | `--projection mlp --hidden-dims 512 1024` gives two hidden layers followed by a third linear layer at the text model width |
| `--activation`, `--dropout` | MLP `relu`, `0` | Hidden layers only. Also supports `gelu`, `silu` and `tanh`. Dropout must be at least 0 and below 1 |
| `--normalization` | `none` | Projection layer normalization at `hidden`, `output` or `both`. Hidden normalization needs an MLP |
| `--bias`, `--init` | Off, `xavier-uniform` | Enable projection biases or use `xavier-normal` or `pytorch` initialization |
| `--freeze-projection` | Off | Keep the projection fixed. Use a trained projection with `--init-from` when appropriate |
| `--freeze-encoder` | Off | Freeze the text encoder |
| `--freeze-decoder` | Off | Freeze the decoder, shared text embeddings and output head. Freeze both encoder and decoder to train only the projection |
| `--init-from` | Unset | Path to `best.pt` or `latest.pt` for a new run. Match the backbone, keypoints and projection architecture. Freezing flags may change |

</details>

<details>
<summary>Training budget, optimization and runtime</summary>

| Argument | Default | How to change it |
|---|---|---|
| `--epochs` or `--max-steps` | 20,000 updates for a fresh ASL run | Supply one budget for all other runs. A step is one optimizer update |
| `--batch-size` | `128` | Effective clips per update. A smaller final batch is retained |
| `--micro-batch-size` or `--accumulation-steps` | Up to 4 clips per forward pass | Choose one. An explicit accumulation count must divide the effective batch size. Loss is weighted by valid token count across micro-batches |
| `--optimizer` | `adafactor` | `adamw` is also available |
| `--pose-lr`, `--t5-lr` | `0.001` each | Initial projection and text model learning rates. For example, `--pose-lr 1e-4 --t5-lr 1e-5`. Frozen parameters receive no updates |
| `--schedule`, `--warmup-steps` | `constant`, `0` | `linear` decays after warm-up. Warm-up counts optimizer updates and must be shorter than the run |
| `--weight-decay`, `--gradient-clip` | `0`, `0` | External gradient clipping applies to AdamW. Adafactor uses internal update clipping |
| `--precision`, `--gradient-checkpointing` | `fp32`, off | Use `bf16` for mixed precision training or enable gradient checkpointing to reduce memory use |
| `--seed`, `--workers` | `42`, `0` | Random seed and additional loader processes |
| `--device` | `cuda` | `cpu` for local checks. The Slurm plan job always uses CPU |
| `--data-root`, `--models-dir` | `data/processed`, `models` | Override local input folders |
| `--run-name` | Timestamp, dataset and model | Choose an unused folder name under `results/` |

</details>

<details>
<summary>Validation and checkpoint selection during training</summary>

| Argument | Default | How to change it |
|---|---|---|
| `--select-on` | Training dataset, or `estsl` for joint runs | Choose `asl` or `estsl` in joint training. Both validation sets are scored |
| `--best-metric` | `BLEU-4` | Minimize `cross_entropy` or `mean_clip_ce`. Maximize `BLEU-1`, `BLEU-2`, `BLEU-3`, `BLEU-4`, `chrF` or `chrF++` |
| `--eval-every` | `0` | Validate after each epoch, or set a positive interval in updates. The final update is evaluated |
| `--patience` | `0` | Early stopping disabled. A positive value counts consecutive validation checks without improvement |
| `--val-batch-size`, `--beams` | `4`, `5` | Reduce validation batch size to save memory. One beam gives greedy decoding |
| `--max-new-tokens` | Target token cap | Maximum generated tokens per sentence |
| `--val-limit` | Full split | First N validation clips per dataset for debugging only |
| `--save-every`, `--log-every` | `250`, `25` | Update intervals. Validation always saves. Set `--save-every 0` for validation saves only |

</details>

<details>
<summary>Independent evaluation and single-clip inference</summary>

| Argument | Default and use |
|---|---|
| `--checkpoint` | Required path to the saved pose-to-text model |
| `--dataset`, `--split` | Defaults to the selection dataset and `val`. Choose `asl`, `estsl` or `both` and `val` or `test` |
| `--target-language` | Uses the saved reference setting. Override with `en`, `et` for EstSL or `native`. This changes scoring references only |
| `--pose-mode` | `real` by default. Accepts `real zero shuffle-clips shuffle-frames mask` in any order |
| `--mask-percent` | One or more percentages from 0 to 100, including decimals. Required for `mask`. Used alone, selects only the masking passes. |
| `--limit` | All clips by default. Set a positive count per dataset for a quick check |
| `--batch-size` | Saved validation batch size or 4 |
| `--beams`, `--max-new-tokens` | Saved decoding settings. Without a saved generation limit, use the target token cap |
| `--seed`, `--workers` | Saved seed or 42 for clip pairing, frame shuffling and keypoint masking. Zero extra workers by default |
| `--data-root`, `--models-dir`, `--device` | `data/processed`, `models` and `cuda`. Use `cpu` for local checks |
| `--run-name` | Unused folder name under `results/evaluation/`. Defaults to the Slurm job ID or a local timestamp |
| `--verify-history` | Recompute validation at the saved step. Keep the original run folder, configuration, history and manifests. Omit language, batch size, decoding and limit overrides |
| `--pose-file` | One processed NPZ. Omit dataset, language, split, pose mode, batch size, limit and history options |

</details>

## Optional checks

These checks help diagnose setup problems or verify changes to the code. Their short runs and limited validation scores are for software testing only.

<details>
<summary>Inspect poses and verify the loader, model or metrics</summary>

The default plotting, loader, model and evaluation checks use both datasets. With EstSL alone, skip the plot job and add `--dataset estsl` to the loader, model and evaluation jobs. For the evaluation check alone, `--check-size 4` controls the sample size, `--output-root` sets the output folder and `--self-test-only` checks known answers. Each command prints its own job ID.

```bash
sbatch --account="$ACCOUNT" slurm/plot_keypoints.sbatch --samples 10 --seed 42
sbatch --account="$ACCOUNT" slurm/check_loader.sbatch --batches 2 \
    --frame-stride 2 --max-frames 256 --max-target-tokens 128
sbatch --account="$ACCOUNT" slurm/check_model.sbatch
sbatch --account="$ACCOUNT" slurm/check_evaluation.sbatch
```

| Check | Where to look |
|---|---|
| Numbered poses | `results/keypoints/<job-id>/overview.png` plus 80 numbered images. Compare 75 and 128 points before and after normalization. `samples.csv` and `coordinates.csv` identify clips, frames and point indices |
| Loader | `results/loader/<job-id>/summary.csv`. Change `--batches 2` to `--batches 0` to read every training batch |
| Model | `results/model_check/<job-id>/parameters.csv` and `summary.csv` |
| Evaluation | `results/evaluation_check/<job-id>/scores.csv` and `predictions.csv`. This check uses a fresh pose projection |

The project trainer uses T5 or mT5. Uni-Sign requires a separate adapter. Its optional mapping check needs raw ASL files, so skip it when using the prepared archives.

</details>

<details>
<summary>Confirm that a joint epoch uses each training clip once</summary>

With both datasets installed, run in the activated environment. This checks the actual training sampler on manifest indices without loading the pose arrays or updating weights.

```bash
python - <<'PY'
from collections import Counter
from types import SimpleNamespace
from torch.utils.data import DataLoader
from src.dataset import PoseDataset
from src.training import epoch_loader

data = PoseDataset(dataset="both", split="train", target_language="en")
options = SimpleNamespace(seed=42, estsl_share=None, batch_size=8, workers=0)
epoch = epoch_loader(DataLoader(data, batch_size=8), options, 1, 0)
indices = list(epoch.dataset.indices)
counts = Counter(data.targets[i].dataset for i in indices)
assert sorted(indices) == list(range(len(data)))
assert counts == {"asl": 31088, "estsl": 190}
print(counts, len(epoch), "batches")
print("NATURAL JOINT SAMPLING VERIFIED")
PY
```

EstSL accounts for about 0.61% of training clips. A short run can process only ASL clips even though both validation sets appear in the log.

</details>

<details>
<summary>Test GPU training, checkpoint restoration and resumption</summary>

This optional check requires ASL. Use a disposable two-update ASL run.

```bash
CHECK="check_${USER}_$(date +%Y%m%d_%H%M%S)"
JOB=$(sbatch --parsable --account="$ACCOUNT" --time=00:20:00 \
    slurm/train.sbatch run --dataset asl --max-steps 2 \
    --batch-size 4 --micro-batch-size 2 --pose-lr 1e-5 --t5-lr 1e-5 \
    --val-batch-size 2 --eval-every 1 --val-limit 4 \
    --max-new-tokens 12 --log-every 1 --run-name "$CHECK")
echo "Job $JOB   results/$CHECK"
```

After it finishes, reproduce the saved aggregate validation scores. The result folder contains `history_check.csv`. The zero and shuffled conditions are scored separately.

```bash
sbatch --account="$ACCOUNT" --time=00:20:00 slurm/evaluate.sbatch \
    --checkpoint "results/$CHECK/checkpoints/best.pt" \
    --verify-history --pose-mode real zero shuffle-clips
```

The accumulation check expects `best.pt` at step 1 and `latest.pt` at step 2 in that two-update run. The resume check only needs EstSL and T5 v1.1 Base. It creates its own temporary EstSL runs and compares interrupted and continuous training.

```bash
sbatch --account="$ACCOUNT" slurm/check_accumulation.sbatch "results/$CHECK"
sbatch --account="$ACCOUNT" slurm/check_resume.sbatch
```

Look for `ACCUMULATION AND VALIDATION CHECK PASSED` in `results/logs/accumulation-<job-id>.out` and `RESUME CHECK PASSED` in `results/logs/resume-<job-id>.out`. The restart comparison is in `results/resume_check/<job-id>/comparison.csv`.

</details>

<details>
<summary>Preview an mT5 run with facial points and a frozen text model</summary>

This CPU preview requires both datasets and checks the configuration only. It uses English references for ASL and Estonian references for EstSL. The 256 → 512 → 1024 → 768 projection should have 1,441,792 trainable parameters.

```bash
sbatch --account="$ACCOUNT" slurm/check_training.sbatch \
    --model mt5-base --dataset both --target-language native \
    --keypoints 128 --projection mlp --hidden-dims 512 1024 \
    --activation relu --dropout 0.1 --freeze-encoder --freeze-decoder \
    --optimizer adamw --pose-lr 1e-4 --schedule linear \
    --select-on estsl --best-metric cross_entropy --epochs 1 --batch-size 8
```

</details>

## Team tracks

Use the commands in [Train or fine-tune](#train-or-fine-tune). Start with the same English baseline across all three tracks. Use T5 v1.1 Base, 75 keypoints, a linear projection, the same splits, seed and decoding settings. Select the final checkpoint by EstSL validation chrF. Keep the EstSL test split for the final comparison.

| Member | Main question | Run and first ablation |
|---|---|---|
| 1. Sequential transfer | Does ASL pretraining help EstSL? | Run A then C. Compare the linear projection with `--projection mlp --hidden-dims 512`. Train and transfer each matching architecture. |
| 2. Joint training | Does training on both languages together help? | Run D with every clip once per epoch. Repeat with `--keypoints 128` to test the 53 additional facial points. Keep `--estsl-share` unset. |
| 3. EstSL only | How well can we translate without ASL training? | Run B as the shared control. Repeat B with `--model mt5-base --target-language en` and then `--model mt5-base --target-language et`. Use a unique `--run-name` each time. |

Compare the three **English** baselines first. Match the number of EstSL training passes in B, C and D and record total updates and GPU time. Joint training processes many more clips per pass. For the language study, keep mT5 fixed, score each language against its own references and inspect the same clips in both languages. A higher score in one language alone cannot establish that its translations are better.

Member 3 can also collect the three members' EstSL results and run the real, zero and shuffled pose checks on the selected checkpoints. Report chrF, chrF++ and BLEU-4 with the seed and split. With just 27 test clips, repeat the main comparisons across the same seeds if resources allow.
