"""Step 13. Restore a Step 12 checkpoint for independent inference or scoring."""

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import sacrebleu
import torch
import transformers

from src.dataset import DATA, FACE_IDS, LANGUAGES, POSE_MODES, ROOT, frame_indices
from src.evaluation import evaluate, write_csv
from src.pose_model import PoseConfig, build_model


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, required=True, help="Step 12 best.pt or latest.pt")
    task = p.add_mutually_exclusive_group()
    task.add_argument(
        "--verify-history",
        action="store_true",
        help="Repeat the original validation settings and check scores",
    )
    task.add_argument(
        "--pose-file", type=Path, help="Generate text for one processed NPZ without any reference"
    )
    p.add_argument(
        "--dataset",
        choices=("asl", "estsl", "both"),
        help="Default is the checkpoint selection dataset",
    )
    p.add_argument("--split", choices=("val", "test"), help="Default val")
    p.add_argument("--pose-mode", nargs="+", choices=POSE_MODES, help="Default real")
    p.add_argument(
        "--target-language",
        choices=LANGUAGES,
        help="Reference language, defaults to training setting",
    )
    p.add_argument("--limit", type=int, help="First N clips per dataset, all by default")
    p.add_argument(
        "--batch-size", type=int, help="Default is the training run's validation batch size"
    )
    p.add_argument("--beams", type=int, help="1 for greedy, otherwise beam search")
    p.add_argument("--max-new-tokens", type=int, help="Override the saved decoding cap")
    p.add_argument("--seed", type=int, help="Pairing seed for shuffled poses")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--run-name", help="Unique folder inside results/evaluation")
    a = p.parse_args()
    if a.run_name is not None and (
        not a.run_name or a.run_name.startswith(".") or Path(a.run_name).name != a.run_name
    ):
        p.error("Use a single, visible folder name for --run-name")
    if a.workers < 0 or (a.seed is not None and a.seed < 0):
        p.error("Workers and seed must be nonnegative")
    if any(v is not None and v < 1 for v in (a.beams, a.batch_size, a.max_new_tokens, a.limit)):
        p.error("Counts must be positive. Omit --limit for the full split.")
    if a.pose_mode and len(a.pose_mode) != len(set(a.pose_mode)):
        p.error("Specify each pose condition only once")
    if a.verify_history:
        if a.split == "test" or any(
            v is not None
            for v in (a.limit, a.batch_size, a.beams, a.max_new_tokens, a.target_language)
        ):
            p.error(
                "--verify-history automatically restores the original validation and decoding settings"
            )
        if a.pose_mode and "real" not in a.pose_mode:
            p.error("Include real poses for comparison with the recorded validation scores")
    if a.pose_file and any(
        v is not None
        for v in (a.dataset, a.split, a.pose_mode, a.target_language, a.limit, a.batch_size)
    ):
        p.error("--pose-file accepts a single processed clip without dataset or reference options")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("Request a GPU via Slurm or explicitly select --device cpu")
    return a


def restore(a):
    """Build the exact saved projection, then strictly load the complete state."""
    path = a.checkpoint.resolve(strict=True)
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item.get("format") != 1 or not {"model_state", "architecture", "step"} <= item.keys():
        raise ValueError("Expected a complete Step 12 checkpoint")
    cfg = PoseConfig(**item["architecture"])
    run = path.parent.parent if path.parent.name == "checkpoints" else None
    saved = item.get("config", {})
    if run and (run / "config.json").is_file():
        with (run / "config.json").open(encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("purpose") != "training" or PoseConfig(**saved["architecture"]) != cfg:
            raise ValueError("Run configuration and checkpoint architecture disagree")
    if a.verify_history and (
        not run
        or not (run / "config.json").is_file()
        or not (run / "training_history.csv").is_file()
    ):
        raise ValueError(
            "Verification needs the original run folder with config.json and training_history.csv"
        )
    train = saved.get("arguments", {})
    step = int(item["step"])
    a.checkpoint = path
    a.beams = a.beams or cfg.beams
    a.max_new_tokens = a.max_new_tokens or train.get("max_new_tokens") or cfg.max_target_tokens
    a.seed = train.get("seed", 42) if a.seed is None else a.seed
    torch.manual_seed(a.seed)
    if not a.pose_file:
        a.dataset = a.dataset or item.get("selected_on") or train.get("select_on") or "asl"
        a.target_language = (
            a.target_language or item.get("target_language") or train.get("target_language", "en")
        )
        a.batch_size = a.batch_size or train.get("val_batch_size", 4)
        a.pose_mode = a.pose_mode or ["real"]
        a.split = a.split or "val"
        if a.verify_history:
            a.limit = train["val_limit"]
        if a.target_language == "et" and a.dataset != "estsl":
            raise ValueError("Estonian references are only available for --dataset estsl")
    state = item.pop("model_state")
    del item  # Drop any optimizer and random state stored in latest.pt.
    print(f"Restoring {path.name} step {step}, {cfg.model}, {cfg.keypoints} keypoints")
    model, tokenizer = build_model(cfg, a.models_dir)
    model.load_state_dict(state, strict=True)
    del state
    model.requires_grad_(False)
    model.to(a.device).eval()
    return model, tokenizer, step, run, saved


def check_history(run, step, scores):
    """Compare real-pose validation with the row for this dataset and step."""
    with (run / "training_history.csv").open(newline="", encoding="utf-8") as f:
        matches = [
            r
            for r in csv.DictReader(f)
            if int(r["global_step"]) == step
            and r["dataset"] == scores["dataset"]
            and r["split"] == "val"
            and r["pose_mode"] == "real"
        ]
    if len(matches) != 1:
        raise ValueError(f"Expected one validation record for {scores['dataset']} at step {step}")
    expected = matches[0]
    checks = []
    for key, actual in scores.items():
        old = expected[key]
        if key in ("cross_entropy", "mean_clip_ce"):
            ok = math.isclose(float(old), float(actual), rel_tol=1e-5, abs_tol=1e-5)
        elif key in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "chrF", "chrF++"):
            ok = math.isclose(float(old), float(actual), rel_tol=0, abs_tol=1e-7)
        else:
            ok = old == str(actual)
        checks.append(
            {
                "dataset": scores["dataset"],
                "step": step,
                "field": key,
                "saved": old,
                "recomputed": actual,
                "status": "PASS" if ok else "FAIL",
            }
        )
    return checks


@torch.inference_mode()
def one_clip(model, tokenizer, a):
    """Read only normalized coordinates and optional face IDs. No text inputs."""
    cfg = model.settings
    with np.load(a.pose_file, allow_pickle=False) as z:
        xy = z["features"]
        if xy.ndim != 2 or xy.shape[1] != 150 or not len(xy):
            raise ValueError("Expected normalized features of shape [frames, 150]")
        if cfg.keypoints == 128:
            if not np.array_equal(z["face53_mp_ids"], FACE_IDS):
                raise ValueError("Wrong order of facial points")
            face = z["face53_xy"]
            if face.shape != (len(xy), 53, 2):
                raise ValueError("Expected face53_xy of shape [frames, 53, 2]")
            xy = np.concatenate((xy, face.reshape(len(xy), 106)), axis=1)
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite pose coordinates")
    indices = frame_indices(len(xy), cfg.max_frames, cfg.frame_stride)
    pose = torch.as_tensor(xy[indices], device=a.device, dtype=torch.float32).unsqueeze(0)
    mask = torch.ones(pose.shape[:2], device=a.device, dtype=torch.long)
    ids = model.generate(pose, mask, num_beams=a.beams, max_new_tokens=a.max_new_tokens)
    text = tokenizer.batch_decode(ids.cpu(), skip_special_tokens=True)[0].strip()
    return {"pose_file": a.pose_file.name, "frames": len(indices), "prediction": text}


def main():
    a = arguments()
    name = (
        a.run_name or os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    output = ROOT / "results" / "evaluation" / name
    if output.exists():
        raise FileExistsError(f"Choose another run name. Already exists: {output}")
    model, tokenizer, step, run, saved = restore(a)
    datasets = [] if a.pose_file else (["asl", "estsl"] if a.dataset == "both" else [a.dataset])
    digests = {}
    for dataset in datasets:
        path = a.data_root / dataset / f"{dataset}_xy_manifest.csv"
        digests[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = saved.get("manifest_sha256", {}).get(dataset)
        if a.verify_history and expected != digests[dataset]:
            raise ValueError(
                f"{dataset} manifest differs from the training run or has no recorded hash"
            )
        if expected and expected != digests[dataset]:
            print(f"WARNING: {dataset} manifest changed since training")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(f"Independent inference only. Output {output}")
    settings = {
        "step": step,
        "architecture": asdict(model.settings),
        "arguments": vars(a),
        "manifest_sha256": digests,
        "training_commit": saved.get("git_commit"),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "sacrebleu": sacrebleu.__version__,
    }
    (output / "config.json").write_text(
        json.dumps(settings, indent=2, default=str) + "\n", encoding="utf-8"
    )
    if a.pose_file:
        prediction = one_clip(model, tokenizer, a)
        write_csv(output / "predictions.csv", [prediction])
        print("Single-clip prediction saved. INFERENCE COMPLETE")
        return

    metrics, predictions, checks = [], [], []
    for dataset in datasets:
        target_ids = None
        for mode in a.pose_mode:
            loader = model.settings.loader(
                tokenizer,
                dataset=dataset,
                split=a.split,
                target_language=a.target_language,
                pose_mode=mode,
                seed=a.seed,
                batch_size=a.batch_size,
                workers=a.workers,
                root=a.data_root,
                shuffle=False,
            )
            print(
                f"Scoring {dataset} {a.split} {mode}, {min(a.limit or len(loader.dataset), len(loader.dataset))} clips"
            )
            scores, rows = evaluate(
                model,
                tokenizer,
                loader,
                num_beams=a.beams,
                max_new_tokens=a.max_new_tokens,
                limit=a.limit,
            )
            ids = [row["example_id"] for row in rows]
            if target_ids is not None and ids != target_ids:
                raise RuntimeError("The target order changed between pose conditions")
            target_ids = ids
            if a.verify_history and mode == "real":
                checks.extend(check_history(run, step, scores))
            metrics.append({"checkpoint": a.checkpoint.name, "step": step, **scores})
            predictions.extend(rows)
            print(
                f"  CE={scores['cross_entropy']:.6f}  BLEU-4={scores['BLEU-4']:.4f}  "
                f"chrF={scores['chrF']:.4f}  chrF++={scores['chrF++']:.4f}"
            )
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "scores.csv", metrics)
    if a.verify_history:
        write_csv(output / "history_check.csv", checks)
        failures = [r["dataset"] + "/" + r["field"] for r in checks if r["status"] != "PASS"]
        if failures:
            raise RuntimeError("See history_check.csv for mismatches: " + ", ".join(failures))
        print(f"VALIDATION HISTORY MATCHED at step {step}")
    print("INDEPENDENT EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
