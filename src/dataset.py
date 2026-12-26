"""Read processed ASL and EstSL clips for T5 or mT5. No files are modified.

Pass pose, attention_mask and labels to the pose-to-text model. The remaining
fields describe the source data for diagnostics and scoring. Uni-Sign needs
its own input adapter.
"""

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SPLITS = ("train", "val", "test")
POSE_MODES = ("real", "zero", "shuffle-clips")
LANGUAGES = ("en", "et", "native")
# MediaPipe mesh IDs in the project's shared face53_xy order.
FACE_IDS = (
    1,
    2,
    4,
    5,
    6,
    14,
    17,
    33,
    55,
    61,
    63,
    65,
    66,
    70,
    78,
    84,
    87,
    88,
    91,
    95,
    105,
    107,
    133,
    144,
    146,
    153,
    158,
    160,
    178,
    181,
    263,
    285,
    291,
    293,
    295,
    296,
    300,
    308,
    314,
    317,
    318,
    321,
    324,
    334,
    336,
    362,
    373,
    375,
    380,
    385,
    387,
    402,
    405,
)


@dataclass(frozen=True)
class Clip:
    dataset: str
    example_id: str
    path: Path
    frames: int
    language: str
    reference: str


def frame_indices(frames, max_frames=128, frame_stride=1):
    """Select existing frames only. Stride 2 keeps frames 0, 2, 4, ..."""
    if min(frames, max_frames, frame_stride) < 1:
        raise ValueError("Frame count, maximum frames and stride must be positive")
    indices = np.arange(0, frames, frame_stride, dtype=np.int64)
    if len(indices) > max_frames:
        # Same rounded linspace as the interim pipeline when frame_stride = 1.
        keep = np.linspace(0, len(indices) - 1, max_frames).round().astype(np.int64)
        indices = indices[keep]
    return indices


def normalized_text(text):
    return " ".join(text.casefold().split())


def read_manifest(root, name, split, language):
    """Use the original split. Open individual NPZ files only when requested."""
    folder = Path(root) / name
    manifest = folder / f"{name}_xy_manifest.csv"
    clips, seen_ids, text_split = [], set(), {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "dataset",
            "example_id",
            "feature_file",
            "split",
            "frames",
            "feature_dim",
            "reference_en",
        }
        if name == "estsl":
            required.add("reference_et")
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{manifest} lacks {sorted(missing)}")
        for row in reader:
            uid, part = row["example_id"], row["split"]
            if not uid or uid in seen_ids or part not in SPLITS or row["dataset"].lower() != name:
                raise ValueError(f"{manifest} has an invalid or duplicate row for {uid!r}")
            seen_ids.add(uid)
            if name == "estsl":
                # All takes of one sentence must stay in the same split.
                for field in ("reference_et", "reference_en"):
                    text = normalized_text(row[field])
                    if not text or text_split.setdefault((field, text), part) != part:
                        raise ValueError(f"{uid} has an empty or cross-split {field}")
            if part != split:
                continue
            path = Path(row["feature_file"])
            if Path(uid).name != uid or path != Path("features") / f"{uid}.npz":
                raise ValueError(f"{uid} has an unexpected feature path in {manifest}")
            target = row[f"reference_{language}"].strip()
            frames = int(row["frames"])
            if not target or frames < 1 or int(row["feature_dim"]) != 150:
                raise ValueError(f"{uid} has an invalid target, length or feature dimension")
            clips.append(Clip(name, uid, folder / path, frames, language, target))
    if not clips:
        raise ValueError(f"No {split} examples in {manifest}")
    return clips


def shuffled_sources(clips, seed):
    """Pair each target with another sentence's pose from the same dataset and split.

    Group repeated translations, then rotate by the largest group. Each pose
    is used once, and repeated EstSL takes cannot match by accident.
    """
    groups = defaultdict(list)
    for i, clip in enumerate(clips):
        groups[normalized_text(clip.reference)].append(i)
    blocks = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(blocks)
    for block in blocks:
        rng.shuffle(block)
    shift = max(map(len, blocks))
    if 2 * shift > len(clips):
        raise ValueError("Too few distinct targets for a one-to-one pose shuffle")
    order = [i for block in blocks for i in block]
    sources = list(clips)
    for i, j in zip(order, order[shift:] + order[:shift]):
        sources[i] = clips[j]
    return sources


def read_pose(clip, split, keypoints, indices):
    """Read normalized XY and point masks. Missing values are already zero-filled."""
    with np.load(clip.path, allow_pickle=False) as z:
        if (
            z["example_id"].item() != clip.example_id
            or z["split"].item() != split
            or z[f"reference_{clip.language}"].item().strip() != clip.reference
        ):
            raise ValueError(f"Manifest and NPZ disagree for {clip.path}")
        if keypoints == 128 and not np.array_equal(z["face53_mp_ids"], FACE_IDS):
            raise ValueError(f"Unexpected face order in {clip.path}")

        features = z["features"]
        if features.shape != (clip.frames, 150):
            raise ValueError(f"Expected {clip.frames} frames of 150 XY values in {clip.path}")
        xy = features.reshape(clip.frames, 75, 2)
        if keypoints == 128:
            xy = np.concatenate((xy, z["face53_xy"]), axis=1)
        if xy.shape != (clip.frames, keypoints, 2) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid coordinate shape or nonfinite values in {clip.path}")

        masks = {}
        for field in ("observed_mask", "imputed_mask", "usable_mask"):
            mask = z[field]
            if keypoints == 128:
                mask = np.concatenate((mask, z["face53_" + field]), axis=1)
            if mask.shape != xy.shape[:2] or (
                mask.dtype != bool and not np.isin(mask, (0, 1)).all()
            ):
                raise ValueError(f"Invalid {field} in {clip.path}")
            masks[field] = mask.astype(bool, copy=False)
        obs, imp, use = masks["observed_mask"], masks["imputed_mask"], masks["usable_mask"]
        if (obs & imp).any() or not np.array_equal(obs | imp, use) or np.any(xy[~use] != 0):
            raise ValueError(f"Inconsistent masks or unfilled coordinates in {clip.path}")

    pose = np.ascontiguousarray(xy[indices].reshape(len(indices), -1), dtype=np.float32)
    return torch.from_numpy(pose), {k: torch.from_numpy(v[indices]) for k, v in masks.items()}


class PoseDataset(Dataset):
    """One item per clip. 'both' combines the original splits without oversampling."""

    def __init__(
        self,
        dataset="asl",
        split="train",
        *,
        root=DATA,
        keypoints=75,
        max_frames=128,
        frame_stride=1,
        target_language="en",
        pose_mode="real",
        seed=42,
    ):
        if dataset not in ("asl", "estsl", "both") or split not in SPLITS:
            raise ValueError("Choose asl, estsl or both, and one of train, val or test")
        if keypoints not in (75, 128) or max_frames < 1 or frame_stride < 1:
            raise ValueError("Use 75 or 128 keypoints and positive frame settings")
        if target_language not in LANGUAGES or pose_mode not in POSE_MODES:
            raise ValueError("Unsupported target language or pose mode")
        if target_language == "et" and dataset != "estsl":
            raise ValueError("ASL has no Estonian references. For ASL + EstSL use en or native.")
        self.split, self.keypoints = split, keypoints
        self.max_frames, self.frame_stride, self.pose_mode = max_frames, frame_stride, pose_mode
        self.targets, self.sources = [], []
        for name in ("asl", "estsl") if dataset == "both" else (dataset,):
            lang = target_language
            if lang == "native":
                lang = "et" if name == "estsl" else "en"
            clips = read_manifest(root, name, split, lang)
            self.targets.extend(clips)
            self.sources.extend(
                shuffled_sources(clips, seed) if pose_mode == "shuffle-clips" else clips
            )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        target, source = self.targets[index], self.sources[index]
        indices = frame_indices(source.frames, self.max_frames, self.frame_stride)
        pose, masks = read_pose(source, self.split, self.keypoints, indices)
        if self.pose_mode == "zero":
            pose.zero_()  # Preserve clip length. Point masks are diagnostics only.
        return {
            "pose": pose,
            "frame_indices": torch.from_numpy(indices),
            **masks,
            "original_frames": source.frames,
            "dataset": target.dataset,
            "example_id": target.example_id,
            "pose_id": source.example_id,
            "reference": target.reference,
            "target_language": target.language,
        }


@dataclass
class PoseCollator:
    """Pad within a batch. Keep full references for BLEU and chrF scoring."""

    tokenizer: object
    max_target_tokens: int = 64

    def __call__(self, rows):
        batch = {
            key: [row[key] for row in rows]
            for key in ("example_id", "pose_id", "dataset", "reference", "target_language")
        }
        for key in ("pose", "frame_indices", "observed_mask", "imputed_mask", "usable_mask"):
            batch[key] = pad_sequence(
                [r[key] for r in rows],
                batch_first=True,
                padding_value=-1 if key == "frame_indices" else 0,
            )
        batch["attention_mask"] = batch["frame_indices"].ge(0).long()
        batch["original_frames"] = torch.tensor([r["original_frames"] for r in rows])

        # Count original tokens including EOS before capping training labels.
        tok = self.tokenizer
        ids = tok(
            text_target=batch["reference"],
            padding=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        batch["original_tokens"] = torch.tensor([len(seq) for seq in ids])
        labels = []
        for seq in ids:
            if not seq or seq[-1] != tok.eos_token_id:
                raise ValueError("Use a T5 or mT5 tokenizer that appends the end-of-sequence token")
            if len(seq) > self.max_target_tokens:
                seq = seq[: self.max_target_tokens - 1] + [tok.eos_token_id]
            labels.append(torch.tensor(seq, dtype=torch.long))
        batch["labels"] = pad_sequence(labels, batch_first=True, padding_value=-100)
        batch["labels"].masked_fill_(batch["labels"].eq(tok.pad_token_id), -100)
        return batch


def make_loader(
    tokenizer,
    *,
    dataset="asl",
    split="train",
    batch_size=128,
    keypoints=75,
    max_frames=128,
    frame_stride=1,
    max_target_tokens=64,
    target_language="en",
    pose_mode="real",
    seed=42,
    workers=0,
    root=DATA,
    shuffle=None,
):
    """Build a CPU loader. Training reshuffles on each pass by default.

    Native targets use English for ASL and Estonian for EstSL. Use mT5 for these.
    For the interim pose settings use 75 points, stride 1 and 128 frames.
    The final, smaller batch is always kept. No optimization happens here.
    """
    if batch_size < 1 or workers < 0 or max_target_tokens < 2:
        raise ValueError("Require batch_size >= 1, workers >= 0 and max_target_tokens >= 2")
    if shuffle is None:
        shuffle = split == "train"
    data = PoseDataset(
        dataset,
        split,
        root=root,
        keypoints=keypoints,
        max_frames=max_frames,
        frame_stride=frame_stride,
        target_language=target_language,
        pose_mode=pose_mode,
        seed=seed,
    )
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
        collate_fn=PoseCollator(tokenizer, max_target_tokens),
    )
