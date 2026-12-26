"""One-device training loop for Step 12. Evaluation is shared with Step 11."""

import csv
import logging
import math
import os
import time
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader, Subset

from .evaluation import evaluate
from .optimization import train_update

LOWER_IS_BETTER = ("cross_entropy", "mean_clip_ce")
METRICS = (*LOWER_IS_BETTER, "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "chrF", "chrF++")
LOG = logging.getLogger("estsl")


def epoch_loader(loader, args, epoch, completed_batches):
    """Recreate the same permutation on resume and skip already processed batches."""
    data = loader.dataset
    rng = torch.Generator().manual_seed(args.seed + epoch)
    if args.estsl_share is None:
        order = torch.randperm(len(data), generator=rng).tolist()
    else:
        # Keep the epoch length fixed. Cycle through each source in random order.
        want = round(args.estsl_share * len(data))
        pool = []
        for name, count in (("asl", len(data) - want), ("estsl", want)):
            ids = [i for i, clip in enumerate(data.targets) if clip.dataset == name]
            if not ids or not count:
                raise ValueError("Both datasets need at least one clip per mixed epoch")
            while count > 0:
                perm = torch.randperm(len(ids), generator=rng).tolist()
                pool.extend(ids[i] for i in perm[:count])
                count -= min(count, len(ids))
        order = [pool[i] for i in torch.randperm(len(pool), generator=rng).tolist()]
    remaining = order[completed_batches * args.batch_size :]
    return DataLoader(
        Subset(data, remaining),
        batch_size=args.batch_size,
        collate_fn=loader.collate_fn,
        num_workers=args.workers,
        generator=rng,
        drop_last=False,
    )


def initial_state():
    return {
        "step": 0,
        "best": None,
        "best_step": None,
        "stale": 0,
        "stopped": False,
        "loss_sum": 0.0,
        "tokens": 0,
        "seconds": 0.0,
        "history": [],
    }


def save_atomic(path, payload):
    """Write next to the destination so a partial file never replaces a good one."""
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def weights(model, step):
    return {
        "format": 1,
        "step": step,
        "architecture": asdict(model.settings),
        "model_state": model.state_dict(),
    }


def load_weights(model, path):
    """Strictly restore both the pose projection and the pretrained backbone."""
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item.get("format") != 1:
        raise ValueError("Expected a Step 12 checkpoint")
    current = asdict(model.settings)
    for name in (
        "model",
        "keypoints",
        "projection",
        "hidden_dims",
        "activation",
        "normalization",
        "bias",
    ):
        if item["architecture"][name] != current[name]:
            raise ValueError(
                f"Checkpoint mismatch for {name}. Match the original model and projection."
            )
    model.load_state_dict(item["model_state"], strict=True)
    return item


def write_history(folder, rows):
    if not rows:
        return
    path = folder / "training_history.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def save_latest(folder, model, optimizer, state, config):
    payload = weights(model, state["step"])
    payload.update(
        optimizer=optimizer.state_dict(),
        state=state,
        config=config,
        rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state() if config["device"] == "cuda" else None,
    )
    save_atomic(folder / "checkpoints" / "latest.pt", payload)


def restore(folder, model, optimizer, config):
    item = load_weights(model, folder / "checkpoints" / "latest.pt")
    if item["config"] != config:
        raise ValueError("Resume configuration or manifest changed")
    optimizer.load_state_dict(item["optimizer"])
    state = item["state"]
    if state["step"] != item["step"]:
        raise ValueError("Checkpoint counters disagree")
    torch.set_rng_state(item["rng"])
    if item["cuda_rng"] is not None:
        torch.cuda.set_rng_state(item["cuda_rng"])
    write_history(folder, state["history"])
    return state


def validate(model, tokenizer, loaders, args, state, folder, epoch, factor):
    start = time.monotonic()
    rows = []
    for name, loader in loaders.items():
        scores, _ = evaluate(
            model, tokenizer, loader, max_new_tokens=args.max_new_tokens, limit=args.val_limit
        )
        rows.append(scores)
        LOG.info(
            "Validation %s step=%d CE=%.4f BLEU-4=%.3f chrF=%.3f chrF++=%.3f",
            name,
            state["step"],
            scores["cross_entropy"],
            scores["BLEU-4"],
            scores["chrF"],
            scores["chrF++"],
        )
    duration = time.monotonic() - start
    score = next(r[args.best_metric] for r in rows if r["dataset"] == args.select_on)
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite selection metric")
    best = state["best"]
    improved = best is None or (
        score < best if args.best_metric in LOWER_IS_BETTER else score > best
    )
    if improved:
        state.update(best=score, best_step=state["step"], stale=0)
        payload = weights(model, state["step"])
        payload.update(
            metric=args.best_metric,
            score=score,
            selected_on=args.select_on,
            target_language=args.target_language,
        )
        save_atomic(folder / "checkpoints" / "best.pt", payload)
    else:
        state["stale"] += 1
    state["stopped"] = bool(args.patience and state["stale"] >= args.patience)
    for row in rows:
        state["history"].append(
            dict(
                epoch=epoch,
                global_step=state["step"],
                train_cross_entropy=state["loss_sum"] / state["tokens"],
                train_tokens=state["tokens"],
                train_time_seconds=state["seconds"],
                validation_time_seconds=duration,
                peak_gpu_allocated_gib=(
                    torch.cuda.max_memory_allocated() / (1024**3)
                    if next(model.parameters()).is_cuda
                    else None
                ),
                lr_factor=factor,
                best_metric=args.best_metric,
                selected_on=args.select_on,
                best_value=state["best"],
                best_step=state["best_step"],
                validation_limit=args.val_limit,
                **row,
            )
        )
    state.update(loss_sum=0.0, tokens=0, seconds=0.0)


def train(model, tokenizer, optimizer, loader, validation, args, folder, config, resume):
    plan = config["plan"]
    total, per_epoch = plan["total_updates"], plan["updates_per_epoch"]
    state = restore(folder, model, optimizer, config) if resume else initial_state()
    if state["stopped"] or state["step"] >= total:
        LOG.info("Run already finished at step %d", state["step"])
        return
    while state["step"] < total and not state["stopped"]:
        complete, offset = divmod(state["step"], per_epoch)
        epoch = complete + 1
        start = time.monotonic()
        for batch in epoch_loader(loader, args, epoch, offset):
            step = state["step"] + 1
            loss, count, factor = train_update(model, batch, optimizer, args, plan, step)
            state["step"] = step
            state["tokens"] += count
            state["loss_sum"] += loss
            state["seconds"] += time.monotonic() - start
            if step == 1 or step % args.log_every == 0:
                LOG.info(
                    "Epoch %d step %d/%d train CE %.5f",
                    epoch,
                    step,
                    total,
                    state["loss_sum"] / state["tokens"],
                )
            due = step == total or step % (args.eval_every or per_epoch) == 0
            if due:
                validate(model, tokenizer, validation, args, state, folder, epoch, factor)
            if due or (args.save_every and step % args.save_every == 0):
                save_latest(folder, model, optimizer, state, config)
                write_history(folder, state["history"])
                LOG.info("Saved step %d", step)
            if step == total or state["stopped"]:
                break
            start = time.monotonic()
    LOG.info(
        "TRAINING COMPLETE step=%d best_step=%d best_%s=%.5f early_stop=%s",
        state["step"],
        state["best_step"],
        args.best_metric,
        state["best"],
        state["stopped"],
    )
