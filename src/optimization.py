"""One optimizer update per loader batch on one device.

The Step 9 loader builds the effective batch on the CPU. Only a small slice
is sent to the device at a time. Every non-padding token gets equal weight.
"""

import math
from contextlib import nullcontext

import torch
from transformers.optimization import Adafactor


def add_optimization_arguments(parser):
    group = parser.add_argument_group("Training budget on one device")
    budget = group.add_mutually_exclusive_group()
    budget.add_argument("--epochs", type=int, help="Complete passes over the training loader")
    budget.add_argument("--max-steps", type=int, help="Total optimizer updates instead of epochs")
    split = group.add_mutually_exclusive_group()
    split.add_argument("--micro-batch-size", type=int, help="Clips per forward pass (default 4)")
    split.add_argument("--accumulation-steps", type=int, help="Equal slices of a full batch")
    group.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    group.add_argument("--gradient-checkpointing", action="store_true")

    group = parser.add_argument_group("Optimizer")
    group.add_argument("--optimizer", choices=("adafactor", "adamw"), default="adafactor")
    group.add_argument("--pose-lr", type=float, default=0.001)
    group.add_argument("--t5-lr", type=float, default=0.001)
    group.add_argument("--weight-decay", type=float, default=0.0)
    group.add_argument(
        "--gradient-clip", type=float, default=0.0, help="AdamW global norm, 0 disables"
    )
    group.add_argument("--schedule", choices=("constant", "linear"), default="constant")
    group.add_argument("--warmup-steps", type=int, default=0)


def make_plan(args, examples):
    """Compute the update count, including a partial final batch each epoch."""
    if min(examples, args.batch_size) < 1:
        raise ValueError("Provide a nonempty training split and a positive batch size")
    for value in (args.epochs, args.max_steps, args.micro_batch_size, args.accumulation_steps):
        if value is not None and value < 1:
            raise ValueError("Budgets and batch sizes must be positive")
    if args.accumulation_steps is not None:
        if args.batch_size % args.accumulation_steps:
            raise ValueError(
                "--accumulation-steps must divide --batch-size, or use --micro-batch-size"
            )
        micro = args.batch_size // args.accumulation_steps
    else:
        micro = min(args.batch_size, args.micro_batch_size or 4)

    per_epoch = math.ceil(examples / args.batch_size)
    if args.epochs is not None:
        steps = args.epochs * per_epoch
    elif args.max_steps is not None:
        steps = args.max_steps
    elif args.dataset == "asl" and args.init_from is None:
        steps = 20_000
    else:
        raise ValueError("Set --epochs or --max-steps for EstSL, joint training or fine-tuning")
    if not 0 <= args.warmup_steps < steps:
        raise ValueError("Warm-up must be nonnegative and shorter than the training budget")
    values = (args.pose_lr, args.t5_lr, args.gradient_clip, args.weight_decay)
    if not all(math.isfinite(x) for x in values) or min(values) < 0 or min(values[:2]) == 0:
        raise ValueError("Use finite positive learning rates and nonnegative clipping and decay")
    if args.optimizer == "adafactor" and args.gradient_clip:
        raise ValueError("Adafactor clips its own updates. Use --gradient-clip only with AdamW")
    return {
        "train_examples": examples,
        "batch_size": args.batch_size,
        "micro_batch_size": micro,
        "accumulation_steps": math.ceil(args.batch_size / micro),
        "last_batch_size": examples % args.batch_size or args.batch_size,
        "updates_per_epoch": per_epoch,
        "total_updates": steps,
        "complete_epochs": steps // per_epoch,
        "extra_updates": steps % per_epoch,
    }


def build_optimizer(model, args):
    """Use Step 10's disjoint parameter groups and skip frozen parameters."""
    groups = []
    for name, params in model.parameter_groups().items():
        active = [p for p in params if p.requires_grad]
        if active:
            lr = args.pose_lr if name == "projection" else args.t5_lr
            groups.append({"name": name, "params": active, "base_lr": lr, "lr": lr})
    if not groups:
        raise ValueError("All components are frozen. Choose at least one trainable component")
    if args.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=args.t5_lr, weight_decay=args.weight_decay)
    return Adafactor(
        groups,
        lr=args.t5_lr,
        weight_decay=args.weight_decay,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
        clip_threshold=1.0,
    )


def lr_factor(step, total, warmup, schedule):
    """One-based step. The first warm-up update uses 1/warmup of the base rate."""
    if not 1 <= step <= total:
        raise ValueError("Optimizer step outside the configured budget")
    if step <= warmup:
        return step / warmup
    if schedule == "linear":
        # Reach zero after completing the budget. The last update is still nonzero.
        return (total - step + 1) / (total - warmup)
    return 1.0


def train_update(model, batch, optimizer, args, plan, step):
    """Perform exactly one update. Return summed loss, token count and LR factor."""
    device = next(model.parameters()).device
    labels = batch["labels"]
    if labels.device.type != "cpu":
        raise ValueError("Pass the CPU loader batch to train_update")
    token_counts = labels.ne(-100).sum(1)
    if (token_counts == 0).any():
        raise ValueError("A training clip has no valid labels")
    n_tokens = int(token_counts.sum())
    factor = lr_factor(step, plan["total_updates"], args.warmup_steps, args.schedule)
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    micro = plan["micro_batch_size"]
    for start in range(0, len(labels), micro):
        part = slice(start, start + micro)
        n = int(token_counts[part].sum())
        # Remove trailing padding within this slice only.
        mask = batch["attention_mask"][part]
        length = int(mask.sum(1).max())
        pose = batch["pose"][part, :length].to(device)
        mask = mask[:, :length].to(device)
        target = labels[part]
        width = int(target.ne(-100).any(0).nonzero()[-1].item()) + 1
        target = target[:, :width].contiguous().to(device)
        context = (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if args.precision == "bf16"
            else nullcontext()
        )
        with context:
            loss = model(pose, mask, target).loss.float()
        # T5 returns mean loss over valid tokens in this slice.
        (loss * (n / n_tokens)).backward()
        total_loss += loss.detach() * n
    if not torch.isfinite(total_loss):
        raise FloatingPointError(f"Nonfinite loss before update {step}")
    params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not params:
        raise RuntimeError("No gradients reached the trainable parameters")
    if args.gradient_clip:
        torch.nn.utils.clip_grad_norm_(params, args.gradient_clip, error_if_nonfinite=True)
    elif not torch.stack([p.grad.detach().norm().isfinite() for p in params]).all():
        raise FloatingPointError(f"Nonfinite gradient before update {step}")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(total_loss), n_tokens, factor
