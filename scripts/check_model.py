"""Step 10. Run a small offline CPU architecture check using Step 9 data.

Run python -m scripts.check_model --help from the repository root.
No optimizer, backward pass, checkpoint changes or quality evaluation.
"""

import argparse
import csv
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import transformers

from src.dataset import DATA, LANGUAGES, ROOT
from src.pose_model import PoseConfig, add_model_arguments, build_model


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_model_arguments(parser)
    check = parser.add_argument_group("CPU check")
    check.add_argument(
        "--dataset",
        choices=("separate", "asl", "estsl"),
        default="separate",
        help="separate checks each dataset independently",
    )
    check.add_argument("--target-language", choices=LANGUAGES, default="en")
    check.add_argument(
        "--check-size", type=int, default=2, help="Maximum training clips to inspect per dataset"
    )
    check.add_argument(
        "--check-tokens", type=int, default=2, help="Maximum new tokens for the generation check"
    )
    check.add_argument("--seed", type=int, default=42)
    check.add_argument("--models-dir", type=Path, default=ROOT / "models")
    check.add_argument("--data-root", type=Path, default=DATA)
    check.add_argument("--output-root", type=Path, default=ROOT / "results" / "model_check")
    args = parser.parse_args()
    if args.check_size < 1 or args.check_tokens < 1:
        parser.error("--check-size and --check-tokens must be positive")
    if args.target_language == "et" and args.dataset != "estsl":
        parser.error("Use --dataset estsl with --target-language et")
    return args


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_parameters(model):
    """Check all freeze flags and ensure shared weights are counted only once."""
    config = model.settings
    counts = model.parameter_counts()
    expected = {
        "projection": not config.freeze_projection,
        "encoder": not config.freeze_encoder,
        "decoder": not config.freeze_decoder,
        "text_embeddings": not config.freeze_decoder,
        "output_head": not config.freeze_decoder,
    }
    for key, active in expected.items():
        row = counts[key]
        require(row["trainable"] == (row["total"] if active else 0), f"Freeze mismatch for {key}")
    require(
        counts["total"]["total"] == sum(p.numel() for p in model.parameters()),
        "Shared parameter counted twice",
    )
    if config.projection == "linear" and config.normalization == "none":
        size = (model.input_dim + int(config.bias)) * model.output_dim
        require(counts["projection"]["total"] == size, "Wrong projection parameter count")
    return counts


@torch.inference_mode()
def check_dataset(name, model, tokenizer, args):
    config = model.settings
    loader = config.loader(
        tokenizer,
        root=args.data_root,
        dataset=name,
        split="train",
        batch_size=min(args.check_size, config.batch_size),
        shuffle=False,
        target_language=args.target_language,
        seed=args.seed,
    )
    batch = next(iter(loader))
    pose, mask, labels = batch["pose"], batch["attention_mask"], batch["labels"]
    b, t = mask.shape
    projected = model.project(pose, mask)
    require(projected.shape == (b, t, model.output_dim), "Incorrect projection shape")
    require(torch.isfinite(projected).all(), "Nonfinite projected coordinates")
    require(not projected[mask == 0].any(), "Nonzero padded embeddings")

    # Labels test the teacher-forced path. No gradients or weight updates.
    out = model(pose, mask, labels)
    require(
        out.logits.shape == (*labels.shape, model.t5.config.vocab_size), "Incorrect logits shape"
    )
    require(torch.isfinite(out.loss) and torch.isfinite(out.logits).all(), "Nonfinite model output")
    del out
    # Generation must succeed with no reference text as input.
    limit = min(args.check_tokens, config.max_target_tokens)
    ids = model.generate(pose, mask, max_new_tokens=limit)
    require(
        ids.ndim == 2 and ids.shape[0] == b and 1 < ids.shape[1] <= limit + 1,
        "Unexpected generated token shape",
    )
    require(
        (ids[:, 0] == model.t5.config.decoder_start_token_id).all(), "Wrong decoder start token"
    )
    require((ids >= 0).all() and (ids < model.t5.config.vocab_size).all(), "Invalid token IDs")
    print(
        f"PASS {name}   pose {list(pose.shape)}   projected {list(projected.shape)}"
        f"   labels {list(labels.shape)}   forward and generation passed"
    )
    return dict(
        dataset=name,
        split="train",
        clips=b,
        frames_in_batch=t,
        input_width=model.input_dim,
        embedding_width=model.output_dim,
        label_length=labels.shape[1],
        generated_steps=ids.shape[1] - 1,
        forward_pass="PASS",
        generation="PASS",
    )


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = arguments()
    config = PoseConfig.from_args(args)
    torch.manual_seed(args.seed)
    run = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output_root / run
    output.mkdir(parents=True, exist_ok=False)
    print(f"CPU check only. No training. Reports in {output}")
    print(f"Loading {config.model} from {args.models_dir}")
    model, tokenizer = build_model(config, args.models_dir)
    model.eval()
    counts = verify_parameters(model)
    print("Projection", model.projection)
    sharing = (
        "shared with text embeddings"
        if model.t5.shared.weight is model.t5.lm_head.weight
        else "separate from text embeddings"
    )
    print(f"Output weights are {sharing}, as specified by the local checkpoint.")
    for name, row in counts.items():
        print(f"{name:16s} {row['total']:>13,} total   {row['trainable']:>13,} trainable")
    if config.freeze_projection:
        print("The initial projection is frozen for this check. It has no learned pose weights.")
    print(
        f"Configured batch size {config.batch_size}. CPU check uses up to"
        f" {min(config.batch_size, args.check_size)} clips per dataset."
    )
    metadata = dict(
        architecture=asdict(config),
        input_width=model.input_dim,
        embedding_width=model.output_dim,
        output_head_tied_to_embeddings=model.t5.shared.weight is model.t5.lm_head.weight,
        dataset=args.dataset,
        target_language=args.target_language,
        split="train",
        seed=args.seed,
        check_size=args.check_size,
        check_tokens=args.check_tokens,
        torch_version=str(torch.__version__),
        transformers_version=transformers.__version__,
    )
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "parameters.csv", [dict(component=k, **v) for k, v in counts.items()])
    datasets = ("asl", "estsl") if args.dataset == "separate" else (args.dataset,)
    rows = [check_dataset(name, model, tokenizer, args) for name in datasets]
    write_csv(output / "summary.csv", rows)
    print("MODEL ARCHITECTURE CHECK COMPLETE")


if __name__ == "__main__":
    main()
