"""Use the same evaluation for validation during training and later inference."""

import csv
from math import fsum
from pathlib import Path

import torch
from torch.nn import functional as F

from .metrics import translation_scores


def masked_loss_sums(logits, labels):
    """Return one negative log-likelihood sum and valid token count per clip.

    T5 shifts the decoder inputs internally. The output positions already
    line up with the unshifted labels. EOS counts, padding (-100) does not.
    """
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B, L, V] and labels [B, L]")
    counts = labels.ne(-100).sum(dim=1)
    if (counts == 0).any():
        raise ValueError("At least one clip has no valid target tokens")
    losses = F.cross_entropy(
        logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none"
    ).reshape_as(labels)
    totals = losses.sum(dim=1, dtype=torch.float64)
    if not torch.isfinite(totals).all():
        raise ValueError("Nonfinite cross-entropy")
    return totals, counts


def summarize(rows):
    """Aggregate once over the whole evaluation subset, never by batch."""
    if not rows:
        raise ValueError("No clips to evaluate")
    tokens = sum(r["tokens"] for r in rows)
    predictions = [r["prediction"] for r in rows]
    scores = {
        "examples": len(rows),
        "tokens": tokens,
        "cross_entropy": fsum(r["loss_sum"] for r in rows) / tokens,
        "mean_clip_ce": fsum(r["loss_sum"] / r["tokens"] for r in rows) / len(rows),
        "shortened_targets": sum(r["target_shortened"] for r in rows),
        "empty_predictions": sum(not p.strip() for p in predictions),
        "unique_predictions": len(set(predictions)),
    }
    scores.update(translation_scores(predictions, [r["reference"] for r in rows]))
    return scores


@torch.inference_mode()
def evaluate(model, tokenizer, loader, *, num_beams=None, max_new_tokens=None, limit=None):
    """Return (scores, prediction_rows) for one Step 9 loader.

    Use a single dataset and split per call. Leave limit=None for complete
    validation. Use a smaller loader batch size if beam search needs more memory.
    No checkpoint is loaded here. The caller supplies the current model.
    """
    config = model.settings
    beams = config.beams if num_beams is None else num_beams
    cap = config.max_target_tokens if max_new_tokens is None else max_new_tokens
    if min(beams, cap) < 1 or (limit is not None and limit < 1):
        raise ValueError("Beam count, generation cap and optional limit must be positive")
    data = loader.dataset
    if data.keypoints != config.keypoints:
        raise ValueError("The keypoint layout must match the model projection")
    if (data.frame_stride, data.max_frames, loader.collate_fn.max_target_tokens) != (
        config.frame_stride,
        config.max_frames,
        config.max_target_tokens,
    ):
        raise ValueError("Build the evaluation loader with model.settings.loader()")
    if not data.targets:
        raise ValueError("Empty split")
    first = data.targets[0]
    if any((c.dataset, c.language) != (first.dataset, first.language) for c in data.targets):
        raise ValueError("Score ASL and EstSL independently, even after joint training")
    expected = len(data) if limit is None else min(limit, len(data))
    details = {
        "model": config.model,
        "keypoints": config.keypoints,
        "dataset": first.dataset,
        "split": data.split,
        "language": first.language,
        "pose_mode": data.pose_mode,
    }
    rows = []
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        for batch in loader:
            n = min(len(batch["example_id"]), expected - len(rows))
            if data.pose_mode == "zero" and batch["pose"][:n].any():
                raise ValueError("Nonzero coordinates in a zero-pose control")
            pose = batch["pose"][:n].to(device)
            mask = batch["attention_mask"][:n].to(device)
            labels = batch["labels"][:n].to(device)

            # Teacher-forced loss. Discard vocabulary logits before beam search.
            output = model(pose, mask, labels)
            totals, counts = masked_loss_sums(output.logits, labels)
            del output
            totals, counts = totals.tolist(), counts.tolist()

            # Free generation only sees the pose and its frame padding mask.
            ids = model.generate(pose, mask, num_beams=beams, max_new_tokens=cap)
            if ids.ndim != 2 or ids.size(0) != n or not 1 < ids.size(1) <= cap + 1:
                raise ValueError("Unexpected T5 generation shape")
            decoded = tokenizer.batch_decode(ids.cpu(), skip_special_tokens=True)
            if len(decoded) != n:
                raise ValueError("Expected one translation per clip")
            for i, prediction in enumerate(decoded):
                rows.append(
                    dict(
                        **details,
                        example_id=batch["example_id"][i],
                        pose_id=batch["pose_id"][i],
                        frames=int(batch["attention_mask"][i].sum()),
                        reference=batch["reference"][i],
                        prediction=prediction.strip(),
                        tokens=counts[i],
                        target_shortened=int(batch["original_tokens"][i])
                        > config.max_target_tokens,
                        loss_sum=totals[i],
                    )
                )
            if len(rows) == expected:
                break
    finally:
        # Resume train mode when called between updates, including freeze settings.
        model.train(was_training)

    if len(rows) != expected or len({r["example_id"] for r in rows}) != expected:
        raise ValueError("The loader omitted or repeated evaluation examples")
    scores = dict(**details, beams=beams, max_new_tokens=cap, **summarize(rows))
    return scores, rows


def write_csv(path, rows):
    """Write a new UTF-8 table. Refuse to overwrite another run."""
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
