"""Check CPU batches, padding and labels without loading model weights or training.

From the project root, run python -m scripts.check_loader --help.
"""

import argparse
import csv
import os
from collections import Counter
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.dataset import DATA, LANGUAGES, POSE_MODES, ROOT, SPLITS, make_loader

MODELS = ("t5-small", "t5-base", "t5-large", "t5-v1_1-base", "mt5-base")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("separate", "asl", "estsl", "both"),
        default="separate",
        help="separate tests each dataset. both mixes them.",
    )
    parser.add_argument(
        "--split",
        choices=(*SPLITS, "all"),
        default="train",
        help="all checks each split separately, never combining splits.",
    )
    parser.add_argument("--keypoints", type=int, nargs="+", choices=(75, 128), default=[75, 128])
    parser.add_argument("--batch-size", type=int, default=128, help="Clips per batch")
    parser.add_argument("--max-frames", type=int, default=128, help="Frame cap after striding")
    parser.add_argument("--frame-stride", type=int, default=1, help="2 takes every other frame")
    parser.add_argument("--max-target-tokens", type=int, default=64, help="Includes end token")
    parser.add_argument(
        "--target-language",
        choices=LANGUAGES,
        default="en",
        help="native uses English for ASL and Estonian for EstSL",
    )
    parser.add_argument("--model", choices=MODELS, help="Local tokenizer directory name")
    parser.add_argument("--pose-mode", choices=POSE_MODES, default="real")
    parser.add_argument("--batches", type=int, default=2, help="Per case. Use 0 for all batches.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0, help="Extra DataLoader processes")
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "loader")
    args = parser.parse_args()
    if args.target_language == "et" and args.dataset != "estsl":
        parser.error("Use --dataset estsl with --target-language et")
    if args.model is None:
        args.model = "t5-v1_1-base" if args.target_language == "en" else "mt5-base"
    if args.batches < 0:
        parser.error("--batches must be 0 or greater")
    return args


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_batch(batch, points, tok, args):
    x, valid, labels = batch["pose"], batch["attention_mask"].bool(), batch["labels"]
    b, t = valid.shape
    require(x.shape == (b, t, 2 * points) and torch.isfinite(x).all(), "Bad pose tensor")
    indices = batch["frame_indices"]
    original = batch["original_frames"]
    after_stride = (original + args.frame_stride - 1) // args.frame_stride
    lengths = after_stride.clamp(max=args.max_frames)
    require(
        t == lengths.max() and torch.equal(valid, torch.arange(t) < lengths[:, None]),
        "Incorrect frame padding",
    )
    require((indices[~valid] == -1).all() and (indices[:, 0] == 0).all(), "Bad frame index")
    require(((indices < original[:, None]) | ~valid).all(), "Frame outside original clip")
    require(((indices[valid] % args.frame_stride) == 0).all(), "Incorrect frame stride")
    require((indices.diff(dim=1)[valid[:, 1:]] > 0).all(), "Repeated or unordered frame")
    use = batch["usable_mask"]
    require(use.shape == (b, t, points) and not use[~valid].any(), "Bad point mask")
    require((x.reshape(b, t, points, 2)[~use] == 0).all(), "Nonzero missing or padded point")
    if args.pose_mode == "zero":
        require(not x.any(), "Zero input check failed")
    for target, source in zip(batch["example_id"], batch["pose_id"]):
        require((source != target) == (args.pose_mode == "shuffle-clips"), "Wrong pose pairing")

    # Compare with the interim pipeline's tokenizer call, including padding = -100.
    expected = tok(
        text_target=batch["reference"],
        padding=True,
        truncation=True,
        max_length=args.max_target_tokens,
        return_tensors="pt",
    )["input_ids"]
    expected[expected == tok.pad_token_id] = -100
    require(torch.equal(labels, expected), "Labels differ from the interim tokenizer method")
    require(labels[labels != -100].numel() > 0, "No target tokens")
    return after_stride, lengths


def check_case(args, tokenizer, dataset, split, points):
    loader = make_loader(
        tokenizer,
        dataset=dataset,
        split=split,
        root=args.data_root,
        batch_size=args.batch_size,
        keypoints=points,
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
        max_target_tokens=args.max_target_tokens,
        target_language=args.target_language,
        pose_mode=args.pose_mode,
        seed=args.seed,
        workers=args.workers,
    )
    n = len(loader.dataset)
    take = min(args.batches or len(loader), len(loader))
    print(
        f"Checking {dataset} {split} | {points} points | {n:,} clips | {take}/{len(loader)} batches"
    )
    counts = Counter()
    seen = set()
    for step, batch in enumerate(islice(loader, take), start=1):
        after_stride, lengths = check_batch(batch, points, tokenizer, args)
        if step == 1:
            print(
                "  First batch   pose",
                list(batch["pose"].shape),
                "  labels",
                list(batch["labels"].shape),
            )
        for name, uid in zip(batch["dataset"], batch["example_id"]):
            require((name, uid) not in seen, f"Duplicate clip {name} {uid}")
            seen.add((name, uid))
            counts[name] += 1
        counts["capped"] += int((after_stride > args.max_frames).sum())
        counts["frames"] += int(lengths.sum())
        counts["truncated"] += int((batch["original_tokens"] > args.max_target_tokens).sum())
        counts["unknown"] += int((batch["labels"] == tokenizer.unk_token_id).sum())
        counts["imputed"] += int(batch["imputed_mask"].sum())
        counts["missing"] += int(lengths.sum()) * points - int(batch["usable_mask"].sum())
        if step % 50 == 0:
            print(f"  Checked {len(seen):,} clips", flush=True)
    require(len(seen) == min(n, take * args.batch_size), "Unexpected number of clips")
    print(
        f"  PASS   checked {len(seen):,}/{n:,} clips   frame cap applied {counts['capped']:,}"
        f"   targets shortened {counts['truncated']:,}   unknown tokens {counts['unknown']:,}"
    )
    return dict(
        dataset=dataset,
        split=split,
        keypoints=points,
        model=args.model,
        target_language=args.target_language,
        pose_mode=args.pose_mode,
        seed=args.seed,
        batch_size=args.batch_size,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
        max_target_tokens=args.max_target_tokens,
        available_clips=n,
        checked_clips=len(seen),
        checked_batches=take,
        asl_clips=counts["asl"],
        estsl_clips=counts["estsl"],
        clips_capped_after_stride=counts["capped"],
        kept_frames=counts["frames"],
        targets_shortened=counts["truncated"],
        unknown_tokens=counts["unknown"],
        interpolated_points=counts["imputed"],
        missing_points=counts["missing"],
    )


def main():
    args = arguments()
    tokenizer = AutoTokenizer.from_pretrained(args.models_dir / args.model, local_files_only=True)
    run = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output_root / run
    output.mkdir(parents=True, exist_ok=False)
    print(
        f"Tokenizer {args.model}   batch size {args.batch_size}   frame stride {args.frame_stride}"
        f"   frame cap {args.max_frames}   token cap {args.max_target_tokens}"
    )
    datasets = ("asl", "estsl") if args.dataset == "separate" else (args.dataset,)
    splits = SPLITS if args.split == "all" else (args.split,)
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for dataset in datasets:
            for split in splits:
                for points in args.keypoints:
                    result = check_case(args, tokenizer, dataset, split, points)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result)
                    stream.flush()
    print("Report", output / "summary.csv")
    print("DATA LOADER CHECK COMPLETE")


if __name__ == "__main__":
    main()
