"""Audit the two-update Step 12B job. Reads the run folder without changing it."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.train import data_loaders
from src.optimization import build_optimizer, train_update
from src.pose_model import PoseConfig, build_model
from src.training import epoch_loader, load_weights


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def full_batch(model, batch):
    """Independent reference. Explicitly select valid logits and sum their losses."""
    device = next(model.parameters()).device
    labels = batch["labels"].to(device)
    valid = labels.ne(-100)
    output = model(batch["pose"].to(device), batch["attention_mask"].to(device), labels)
    individual = F.cross_entropy(output.logits[valid].float(), labels[valid], reduction="none")
    counts = valid.sum(1)
    # A mean over all tokens and a separate mean giving each clip equal weight.
    clip_losses = torch.split(individual.detach().double(), counts.tolist())
    return (
        individual.mean(),
        individual.numel(),
        torch.stack([x.mean() for x in clip_losses]).mean(),
    )


def turn_off_dropout(module, inputs):
    # train_update calls train() before its loop. Use evaluation mode for both
    # paths so random dropout masks cannot change the comparison. Gradients stay on.
    module.eval()


def compare_gradients(model, reference):
    """Compare every trainable gradient before the optimizer can change weights."""
    for name, params in model.parameter_groups().items():
        params = [p for p in params if p.requires_grad]
        if not params:
            continue
        error_sq = []
        reference_sq = []
        for p in params:
            require(p.grad is not None, f"Missing accumulated gradient in {name}")
            ref = reference[id(p)]
            error_sq.append((p.grad.detach() - ref).norm().double().square())
            reference_sq.append(ref.norm().double().square())
        error = torch.stack(error_sq).sum().sqrt().item()
        norm = torch.stack(reference_sq).sum().sqrt().item()
        relative = error / max(norm, 1e-12)
        print(f"  {name:16s} reference_norm={norm:.6g} relative_L2_error={relative:.3g}")
        require(
            math.isfinite(norm) and math.isfinite(error) and error <= 1e-6 + 5e-4 * norm,
            f"Gradient discrepancy in {name}. Review the numerical differences.",
        )


def check_update(model, batch, args, plan, step, row):
    model.eval()
    model.zero_grad(set_to_none=True)
    loss, count, _ = full_batch(model, batch)
    require(count == int(row["train_tokens"]), "Different training token count from the saved job")
    loss.backward()
    expected = loss.item()
    del loss
    reference = {}
    for p in model.parameters():
        if p.requires_grad:
            require(p.grad is not None, "A trainable parameter has no full-batch gradient")
            reference[id(p)] = p.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    optimizer = build_optimizer(model, args)
    calls, tokens = [], []

    def observe(module, inputs):
        turn_off_dropout(module, inputs)
        tokens.append(int(inputs[2].ne(-100).sum()))

    def before_step(opt, positional, keyword):
        calls.append(True)
        compare_gradients(model, reference)

    # Use the actual training function on the in-memory model only. Nothing is saved.
    hook = model.register_forward_pre_hook(observe)
    monitor = optimizer.register_step_pre_hook(before_step)
    try:
        summed, actual_count, _ = train_update(model, batch, optimizer, args, plan, step)
    finally:
        monitor.remove()
        hook.remove()
    actual = summed / actual_count
    print(f"  valid tokens {tokens} = {count}  full CE={expected:.8f}  split CE={actual:.8f}")
    require(
        len(calls) == 1 and len(tokens) == 2, "Expected two micro-batches and one optimizer step"
    )
    require(actual_count == count == sum(tokens), "Token totals disagree")
    require(math.isclose(expected, actual, rel_tol=1e-5, abs_tol=1e-6), "Training loss mismatch")
    print(f"PASS training batch {step} with dropout disabled")


@torch.no_grad()
def check_validation(model, batch, row):
    model.eval()
    ce, n, clip_ce = full_batch(model, batch)
    require(n == int(row["tokens"]), "Validation token counts differ")
    for key, value in (("cross_entropy", ce.item()), ("mean_clip_ce", clip_ce.item())):
        stored = float(row[key])
        print(f"  {key} saved={stored:.8f}  recomputed={value:.8f}")
        require(
            math.isclose(value, stored, rel_tol=1e-5, abs_tol=1e-6),
            f"{key} differs from training_history.csv. Check the run and input files.",
        )
    print(f"PASS validation step {row['global_step']} ({n} tokens)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Step 12B results directory")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli = parser.parse_args()
    saved = json.loads((cli.folder / "config.json").read_text(encoding="utf-8"))
    args, plan = argparse.Namespace(**saved["arguments"]), saved["plan"]
    with (cli.folder / "training_history.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(
        saved["purpose"] == "training"
        and args.dataset == "asl"
        and args.batch_size == 4
        and plan["micro_batch_size"] == 2
        and args.precision == "fp32"
        and not args.gradient_clip
        and not args.init_from
        and args.val_limit == 4
        and [r["global_step"] for r in rows] == ["1", "2"],
        "Use the two-update ASL verification run (batch 4 split into 2 + 2, FP32)",
    )
    manifest = Path(args.data_root) / "asl" / "asl_xy_manifest.csv"
    require(
        hashlib.sha256(manifest.read_bytes()).hexdigest() == saved["manifest_sha256"]["asl"],
        "The ASL manifest has changed",
    )
    if cli.device == "cuda":
        require(torch.cuda.is_available(), "Request a GPU via Slurm")
        print("GPU", torch.cuda.get_device_name())
    print("Controlled comparison only. No run files will be written.")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    config = PoseConfig(**saved["architecture"])
    model, tokenizer = build_model(config, args.models_dir)
    model.to(cli.device)
    train, validation = data_loaders(args, config, tokenizer)
    batches = iter(epoch_loader(train, args, epoch=1, completed_batches=0))
    val = validation["asl"]
    val_batch = val.collate_fn([val.dataset[i] for i in range(4)])
    # In the original check, best.pt was step 1 and latest.pt was step 2.
    for step, filename in enumerate(("best.pt", "latest.pt"), start=1):
        batch = next(batches)
        require(len(batch["labels"]) == 4, "Need four clips for this comparison")
        print(f"Comparing training batch {step}, full 4 vs accumulated 2 + 2")
        check_update(model, batch, args, plan, step, rows[step - 1])
        # Replace the temporary weights with the actual checkpoint for validation.
        checkpoint = load_weights(model, cli.folder / "checkpoints" / filename)
        require(checkpoint["step"] == step, f"Expected {filename} from step {step}")
        del checkpoint
        check_validation(model, val_batch, rows[step - 1])
    print("ACCUMULATION AND VALIDATION CHECK PASSED")


if __name__ == "__main__":
    main()
