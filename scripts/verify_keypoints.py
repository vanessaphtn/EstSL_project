#!/usr/bin/env python3
"""Read-only audit of EstSL XY WithFace and the raw How2Sign landmark cache.

Run from the project root. Every frame contributes to the audit. Figures are
selected from training only. This program never creates training features on disk.
For example, python scripts/verify_keypoints.py --keypoints 75 128 --samples 2
uses the original 75 points and the same 75 with 53 extra face points.
"""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# Source: martinctl/how2sign-asl-landmarks at the project's pinned revision.
REV = "b542692e3102e7565800216c494a23c4a11551da"
FACE = [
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
]
ANCHORS = {0: 1, 1: 362, 2: 473, 3: 263, 4: 133, 5: 468, 6: 33, 9: 291, 10: 61}
BLOCKS = [("pose", 0, 33), ("left_hand", 33, 54), ("right_hand", 54, 75), ("face_asl", 75, 128)]
SPLITS = {"EstSL": dict(train=190, val=25, test=27), "ASL": dict(train=31088, val=1739, test=2349)}
POSE = (
    "nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye right_eye_outer "
    "left_ear right_ear mouth_left mouth_right left_shoulder right_shoulder left_elbow "
    "right_elbow left_wrist right_wrist left_pinky right_pinky left_index right_index "
    "left_thumb right_thumb left_hip right_hip left_knee right_knee left_ankle right_ankle "
    "left_heel right_heel left_foot_index right_foot_index"
).split()
HAND = ["wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"] + [
    f"{finger}_{joint}"
    for finger in ("index", "middle", "ring", "pinky")
    for joint in ("mcp", "pip", "dip", "tip")
]
LABELS = (
    POSE
    + ["left_hand_" + x for x in HAND]
    + ["right_hand_" + x for x in HAND]
    + [f"face_mesh_{i}" for i in FACE]
)


def need(value, message):
    if not value:
        raise ValueError(message)


def csv_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(file, rows):
    with file.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def data_file(root, name):
    file = (root / name).resolve()
    need(file.is_relative_to(root.resolve()), f"Path escapes dataset: {name}")
    return file


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_keypoints(xy, usable, count=75):
    """Select a clip view without overwriting the input. Return XY and a point mask.

    The mask means usable after interpolation. It is not a detection probability.
    """
    need(
        count in (75, 128)
        and xy.ndim == 3
        and xy.shape[1] in (75, 128)
        and xy.shape[1] >= count
        and xy.shape[2] == 2
        and usable.shape == xy.shape[:2],
        "Invalid pose selection",
    )
    return xy[:, :count].reshape(len(xy), 2 * count).copy(), usable[:, :count].copy()


def normalize(coords, valid):
    """Independent check of interpolation, per-frame centering and clip scaling."""
    xy = coords.astype(np.float64, copy=True)
    observed = valid.astype(bool) & np.isfinite(xy).all(2)
    xy[~observed] = np.nan
    # Use the nearest original observation on each side. Never fill end gaps.
    if not observed.all():
        t = np.arange(len(xy))[:, None]
        before = np.maximum.accumulate(np.where(observed, t, -1), axis=0)
        after = np.minimum.accumulate(np.where(observed, t, len(xy))[::-1], axis=0)[::-1]
        r, j = np.where(~observed & (before >= 0) & (after < len(xy)) & (after - before <= 6))
        lo, hi = before[r, j], after[r, j]
        weight = ((r - lo) / (hi - lo))[:, None]
        xy[r, j] = xy[lo, j] + weight * (xy[hi, j] - xy[lo, j])
    usable = np.isfinite(xy).all(2)
    both = usable[:, 11] & usable[:, 12]
    widths = np.linalg.norm(xy[both, 11] - xy[both, 12], axis=1)
    widths = widths[np.isfinite(widths) & (widths > 1e-6)]
    center = np.zeros((len(xy), 2))
    scale = None
    if len(widths):
        scale = float(np.median(widths))
        mid = (xy[both, 11] + xy[both, 12]) / 2
        for d in (0, 1):
            center[:, d] = np.interp(np.arange(len(xy)), np.flatnonzero(both), mid[:, d])
        xy = (xy - center[:, None, :]) / scale
    xy[~usable] = 0
    return xy.astype(np.float32), observed, usable, center, scale


def check_stored(z, clip, norm, obs, use, center, scale):
    for prefix, section in [("", slice(0, 75)), ("face53_", slice(75, 128))]:
        for key, expected in [
            ("xy", norm),
            ("observed_mask", obs),
            ("usable_mask", use),
            ("imputed_mask", use & ~obs),
        ]:
            stored, wanted = z[prefix + key], expected[:, section]
            need(
                stored.shape == wanted.shape
                and (
                    np.allclose(stored, wanted, atol=2e-6, rtol=1e-5)
                    if key == "xy"
                    else np.array_equal(stored, wanted)
                ),
                f"{clip}: {prefix}{key} differs from source",
            )
    base, _ = select_keypoints(z["xy"], z["usable_mask"], 75)
    need(np.array_equal(z["features"], base), f"{clip}: wrong XY flattening")
    need(np.array_equal(z["face53_mp_ids"], FACE), f"{clip}: face order differs")
    need(bool(z["shoulder_normalized"]) == (scale is not None), f"{clip}: normalization flag")
    if scale is not None:
        need(
            np.allclose(z["shoulder_midpoint_xy"], center, atol=1e-6)
            and np.isclose(float(z["median_shoulder_width"]), scale),
            f"{clip}: shoulder transform",
        )


def estsl_inputs(folder, output):
    hashes = json.loads((folder / "checksums.json").read_text())
    for name, fingerprint in hashes.items():
        need(hash_file(data_file(folder, name)) == fingerprint, f"EstSL transfer mismatch: {name}")
    rows = csv_rows(folder / "estsl_xy_manifest.csv")
    files = {r["feature_file"] for r in rows}
    metadata = {
        "estsl_xy_manifest.csv",
        "face53_mapping.csv",
        "face_audit.csv",
        "face_summary.json",
        "unisign18_proposed.csv",
    }
    need(
        set(hashes) == files | metadata and len(files) == len(rows), "Checksum coverage differs from manifest"
    )
    need(files == {f"features/{p.name}" for p in (folder / "features").glob("*.npz")}, "EstSL file list")
    need(Counter(r["split"] for r in rows) == SPLITS["EstSL"], "EstSL split counts")
    face_csv = csv_rows(folder / "face53_mapping.csv")
    mapped = [
        (int(r["face53_index"]), int(r["how2sign_index"]), int(r["estsl_face_mesh_id"])) for r in face_csv
    ]
    need(mapped == [(j, 75 + j, m) for j, m in enumerate(FACE)], "EstSL mapping order")
    summary = json.loads((folder / "face_summary.json").read_text())
    need(summary["how2sign_revision"] == REV, "How2Sign revision mismatch")
    audit = {r["example_id"]: r for r in csv_rows(folder / "face_audit.csv")}
    need(len(audit) == len(rows) == len({r["example_id"] for r in rows}), "Duplicate EstSL IDs")
    for lang in ("reference_et", "reference_en"):
        seen = {}
        for r in rows:
            text = " ".join(r[lang].casefold().split())
            need(text and seen.setdefault(text, r["split"]) == r["split"], f"{lang} crosses splits")
        output["distinct_" + lang] = len(seen)
    proxy = csv_rows(folder / "unisign18_proposed.csv")
    coco = [int(r["coco_wholebody_id"]) for r in proxy]
    candidates = [int(r["proposed_mediapipe_id"]) for r in proxy]
    need(
        coco == list(range(23, 40, 2)) + list(range(83, 91)) + [53]
        and [int(r["unisign_slot"]) for r in proxy] == list(range(18))
        and len(set(candidates)) == 18
        and all(0 <= i < 478 for i in candidates),
        "Proxy index metadata",
    )
    for mesh, r in zip(candidates, proxy):
        need(r["how2sign_index"] == (str(75 + FACE.index(mesh)) if mesh in FACE else ""), "Proxy overlap")
    output["proxy_mesh_ids_in_face53"] = sorted(set(candidates) & set(FACE))
    output["checksummed_files"] = len(hashes)
    status_counts = Counter()
    print(f"EstSL transfer verified. {len(hashes)} checksums agree.", flush=True)
    for r in rows:
        clip, n = r["example_id"], int(r["frames"])
        need(n > 0 and int(r["feature_dim"]) == 150, f"{clip}: dimensions")
        with np.load(data_file(folder, r["feature_file"]), allow_pickle=False) as z:
            for k in ("split", "example_id", "reference_en", "reference_et"):
                need(z[k].item() == r[k], f"{clip}: {k} differs from manifest")
            body, face, status = z["body75_xyz"], z["face_mesh_xyz"], z["face_status"].astype(str)
            need(
                body.shape == (n, 75, 3) and face.shape == (n, 478, 3) and status.shape == (n,),
                f"{clip}: raw shape mismatch",
            )
            status_counts.update(status.tolist())
            good = np.isfinite(face).all(2)
            good[~np.any(np.isfinite(face) & (face != 0), axis=(1, 2))] = False
            a, b = list(ANCHORS), list(ANCHORS.values())
            ok = np.isfinite(body[:, a, :2]).all(2) & good[:, b]
            agree = np.isclose(body[:, a, :2], face[:, b, :2], atol=1e-6, rtol=1e-5).all(2) & ok
            info = audit[clip]
            for k, v in [
                ("frames", n),
                ("anchor_checks", ok.sum()),
                ("anchor_matches", agree.sum()),
                ("frames_without_face", (~good.any(1)).sum()),
                ("face53_available", good[:, FACE].sum()),
            ]:
                need(int(info[k]) == v, f"{clip}: face audit mismatch for {k}")
            ids = FACE + candidates
            raw = np.concatenate([body[:, :, :2], face[:, ids, :2]], axis=1)
            valid = np.column_stack([np.isfinite(body).all(2), good[:, ids]])
            all_xy, obs, use, center, scale = normalize(raw, valid)
            need(
                np.array_equal(z["face18_proxy_mp_ids"], candidates)
                and np.array_equal(z["face18_proxy_coco_ids"], coco),
                f"{clip}: proposed mapping order",
            )
            for key, val in [
                ("xy", all_xy),
                ("observed_mask", obs),
                ("usable_mask", use),
                ("imputed_mask", use & ~obs),
            ]:
                need(np.allclose(z["face18_proxy_" + key], val[:, 128:], atol=2e-6), f"{clip}: proxy {key}")
            norm, obs, use = all_xy[:, :128], obs[:, :128], use[:, :128]
            check_stored(z, clip, norm, obs, use, center, scale)
            measures = dict(
                anchor_checks=int(ok.sum()),
                anchor_matches=int(agree.sum()),
                ramped_frames=int(np.char.startswith(status, "RAMPED_").sum()),
            )
            yield clip, r["split"], raw[:, :128], norm, obs, use, scale, status, measures, None
    need(
        dict(status_counts) == summary["face_status_counts"]
        and sum(status_counts.values()) == summary["frames"],
        "Status counts differ from summary",
    )
    output["face_status_counts"] = dict(status_counts)


def asl_inputs(folder, processed, output):
    cfg = json.loads((folder / "preprocessing_config.json").read_text(encoding="utf-8-sig"))
    blocks = [(b["name"], b["start"], b["end"]) for b in cfg["landmark_blocks"]]
    need(blocks == BLOCKS and cfg["asl_face_landmarks"] == FACE, "How2Sign keypoint order mismatch")
    df = pd.read_parquet(folder / "metadata.parquet")
    need(
        Counter(df.split) == SPLITS["ASL"]
        and df.sentence_name.is_unique
        and df.sample_key.is_unique
        and df.shard_file.nunique() == 2534,
        "How2Sign inventory mismatch",
    )
    need(df.sentence.fillna("").str.strip().ne("").all(), "Missing English ASL target")
    output["processed_comparison"] = str(processed) if processed else "raw only"
    # Independent of the stored XY normalization. Compare with named distances
    # in the original cache. Left/right-specific pairs can reveal swapped hands.
    geometry_names = cfg["geometric_feature_names"]
    pairs = {
        "wrist": [
            (f"{side}_wrist_to_{target}", wrist, j)
            for side, wrist in [("left", 33), ("right", 54)]
            for target, j in [("left_shoulder", 11), ("right_shoulder", 12), ("nose", 0)]
        ],
        "tip": [
            (finger + "_tip_distance", 37 + 4 * i, 58 + 4 * i)
            for i, finger in enumerate(("thumb", "index", "middle", "ring", "pinky"))
        ],
        "face": [("mouth_opening", 80, 81), ("mouth_width", 84, 107), ("eye_distance", 82, 105)],
    }
    tests = [entry for group in pairs.values() for entry in group]
    cols = [geometry_names.index(entry[0]) for entry in tests]
    first, second = [np.array([entry[i] for entry in tests]) for i in (1, 2)]
    output["distance_checks"] = {label: [a, b] for label, a, b in tests}
    for i, (shard, group) in enumerate(df.groupby("shard_file", sort=False), 1):
        if i == 1 or i % 200 == 0:
            print(f"ASL shard {i}/{df.shard_file.nunique()}", flush=True)
        with np.load(data_file(folder, shard), allow_pickle=False) as z:
            for r in group.itertuples(index=False):
                clip, n, k = r.sentence_name, int(r.n_frames), r.sample_key + "__"
                xyz, valid = z[k + "landmarks_image"], z[k + "valid_mask"]
                need(np.all((valid == 0) | (valid == 1)), f"{clip}: nonbinary ASL mask")
                valid = valid.astype(bool)
                need(
                    xyz.shape == (n, 128, 3)
                    and valid.shape == (n, 128)
                    and n > 0
                    and min(r.frame_width, r.frame_height) > 0,
                    f"{clip}: raw dimensions",
                )
                size = (int(r.frame_width), int(r.frame_height))
                raw = xyz[:, :, :2].astype(float) * size
                corrected = xyz[:, :, :2].astype(float)
                corrected[:, :, 0] *= size[0] / size[1]
                norm, obs, use, center, scale = normalize(corrected, valid)
                if processed:
                    with np.load(data_file(processed, f"features/{clip}.npz"), allow_pickle=False) as f:
                        need(
                            f["example_id"].item() == clip
                            and f["split"].item() == r.split
                            and f["reference_en"].item() == r.sentence,
                            f"{clip}: metadata differs",
                        )
                        check_stored(f, clip, norm, obs, use, center, scale)
                d = np.linalg.norm(xyz[:, first] - xyz[:, second], axis=2)
                expected = z[k + "features_geometric"][:, cols]
                ok = obs[:, first] & obs[:, second] & np.isfinite(d) & np.isfinite(expected)
                hit = ok & np.isclose(d, expected, rtol=1e-5, atol=1e-5)
                scores = z[k + "handedness_scores"]
                need(scores.shape == (n, 2), f"{clip}: unexpected hand scores")
                checks = dict(
                    outside_image_points=int((obs & ((raw < 0) | (raw > size)).any(2)).sum()),
                    valid_with_nonfinite_xy=int((valid & ~obs).sum()),
                )
                start = 0
                for group_name, group_tests in pairs.items():
                    end = start + len(group_tests)
                    checks[group_name + "_checks"] = int(ok[:, start:end].sum())
                    checks[group_name + "_matches"] = int(hit[:, start:end].sum())
                    start = end
                yield (
                    clip,
                    r.split,
                    raw,
                    norm,
                    obs,
                    use,
                    (scale * size[1] if scale else None),
                    None,
                    checks,
                    size,
                )


def geometry(xy, obs):
    """Diagnostics use available points only. Occlusions and crossing hands can affect them."""
    nose = obs[:, [0, 11, 12]].all(1)
    ans = dict(
        nose_frames=int(nose.sum()), nose_above=int((nose & (xy[:, 0, 1] < xy[:, [11, 12], 1].mean(1))).sum())
    )
    for side, root, own, other in (("left", 33, 15, 16), ("right", 54, 16, 15)):
        ok = obs[:, [root, own, other]].all(1)

        def dist(j, root=root):
            return np.linalg.norm(xy[:, root] - xy[:, j], axis=1)

        ans[side + "_frames"] = int(ok.sum())
        ans[side + "_nearer"] = int((ok & (dist(own) < dist(other))).sum())
    return ans


def key_map():
    rows = []
    for group, start, end in BLOCKS:
        for i in range(start, end):
            rows.append(
                dict(
                    point=i,
                    group=group,
                    label=LABELS[i],
                    group_index=i - start,
                    estsl_mesh_id=FACE[i - 75] if i >= 75 else "",
                    x_column=2 * i,
                    y_column=2 * i + 1,
                    in_baseline=int(i < 75),
                )
            )
    return rows


def audit(name, stream, args, folder, report):
    rows, flags = [], []
    totals, splits = Counter(), Counter()
    freq = np.zeros((128, 3), np.int64)
    chosen = {}
    train_index = 0
    for clip, split, raw, xy, obs, use, scale, status, checks, size in stream:
        n = len(raw)
        splits[split] += n
        need(np.isfinite(xy).all() and np.all(xy[~use] == 0), f"{clip}: invalid fill values")
        ob, im, missing = obs.sum(0), (use & ~obs).sum(0), (~use).sum(0)
        freq += np.stack([ob, im, missing], 1)
        details = dict(
            frames=n,
            normalized_clips=int(scale is not None),
            frames_75_available=int(obs[:, :75].all(1).sum()),
            frames_128_available=int(obs.all(1).sum()),
            frames_all_face53=int(obs[:, 75:].all(1).sum()),
            frames_no_face53=int((~obs[:, 75:].any(1)).sum()),
            frames_full_after_imputation=int(use.all(1).sum()),
            missing_points=int(missing.sum()),
            interpolated_points=int(im.sum()),
            **geometry(xy, obs),
            **checks,
        )
        reasons = []
        if scale is None:
            reasons.append("no usable shoulder width")
        for side in ("left", "right"):
            if details[side + "_frames"] and 2 * details[side + "_nearer"] <= details[side + "_frames"]:
                reasons.append(
                    side + " hand nearer opposite wrist or tied on at least half the checked frames"
                )
        if details["frames_no_face53"] == n:
            reasons.append("no face53 observations")
        if details.get("valid_with_nonfinite_xy", 0):
            reasons.append("valid_mask includes non-finite XY")
        if details["nose_frames"] and 2 * details["nose_above"] <= details["nose_frames"]:
            reasons.append("nose below shoulder line or tied on at least half the checked frames")
        for check in ("anchor", "tip", "wrist", "face"):
            if details.get(check + "_checks") != details.get(check + "_matches"):
                reasons.append(check + " disagreement")
        totals.update(details)
        row = dict(example_id=clip, split=split, **details, review=" | ".join(reasons))
        rows.append(row)
        if reasons:
            flags.append(row)
        # One training example with good coverage per contiguous training segment.
        if split == "train" and args.samples:
            slot = train_index * args.samples // SPLITS[name]["train"]
            train_index += 1
            if scale is None:
                continue
            score = obs.sum(1).astype(float) + 200 * obs[:, [11, 12]].all(1)
            if status is not None:
                score += 0.3 * (status == "RDF")
            score -= np.abs(np.linspace(-0.1, 0.1, n))
            t = int(score.argmax())
            if not obs[t, [11, 12]].all():
                continue
            value = (int(obs[t].sum()), int(status is None or status[t] == "RDF"))
            if slot not in chosen or value > chosen[slot]["score"]:
                chosen[slot] = dict(
                    dataset=name,
                    clip=clip,
                    t=t,
                    size=size,
                    score=value,
                    status=status[t] if status is not None else "valid_mask",
                    scale=scale,
                    raw=raw[t].copy(),
                    xy=xy[t].copy(),
                    obs=obs[t].copy(),
                    use=use[t].copy(),
                )
    need(Counter(r["split"] for r in rows) == SPLITS[name], f"{name}: clip count mismatch")
    need(np.all(freq.sum(1) == totals["frames"]), "Availability totals disagree")
    report.update(clips=len(rows), frames_by_split=dict(splits), **dict(totals), clips_flagged=len(flags))
    if name == "EstSL":
        original = json.loads((args.estsl / "face_summary.json").read_text())
        for k in ("frames", "anchor_checks", "anchor_matches", "clips"):
            need(original[k] == report[k], f"EstSL differs from face_summary.json for {k}")
    write_csv(folder / f"{name}_clips.csv", rows)
    write_csv(
        folder / f"{name}_points.csv",
        [
            dict(
                **row,
                available=int(freq[i, 0]),
                interpolated=int(freq[i, 1]),
                missing=int(freq[i, 2]),
                available_pct=round(100 * freq[i, 0] / totals["frames"], 4),
            )
            for i, row in enumerate(key_map())
        ],
    )
    if flags:
        write_csv(folder / f"{name}_review.csv", flags)
    print(f"{name}   {len(rows):,} clips   {totals['frames']:,} frames   {len(flags):,} flagged for review")
    return [chosen[k] for k in sorted(chosen)]


# Slide graphics. Every point number is a zero-based global input index.
W, H = 2400, 1350
ink, muted, rule, pale, white = "#112E42", "#445E73", "#D5E1E9", "#F1F6F9", "#FFFFFF"
teal, orange, slate, violet = "#00796E", "#C34D16", "#365675", "#7442BD"
CHAINS = [
    [0, 1, 2, 3, 7],
    [0, 4, 5, 6, 8],
    [9, 10],
    [11, 12, 24, 23, 11],
    [11, 13, 15],
    [12, 14, 16],
    [15, 17, 19, 15, 21],
    [16, 18, 20, 16, 22],
    [23, 25, 27, 29, 31, 27],
    [24, 26, 28, 30, 32, 28],
]
for start in (33, 54):
    CHAINS.extend(
        [
            [start + i for i in part]
            for part in [
                [0, 1, 2, 3, 4],
                [0, 5, 6, 7, 8],
                [5, 9, 10, 11, 12],
                [9, 13, 14, 15, 16],
                [13, 17, 18, 19, 20],
                [17, 0],
            ]
        ]
    )
EDGES = [(a, b) for chain in CHAINS for a, b in zip(chain, chain[1:])]


def color(i):
    if i >= 75:
        return violet
    if i == 0:
        return slate
    if i >= 33:
        return teal if i <= 53 else orange
    return teal if i in (1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31) else orange


@lru_cache(None)
def font(size, bold):
    for family in ("DejaVuSans", "LiberationSans", "Arial"):
        file = family + ("-Bold" if bold else "") + ".ttf"
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(x, y, value, size=27, c=ink, bold=False, anchor="lm"):
    draw.text((int(x), int(y)), str(value), fill=c, font=font(size, bold), anchor=anchor)


def line(a, b, c=rule, w=3):
    draw.line([tuple(a), tuple(b)], fill=c, width=w)


def dot(p, r, c, fill=True):
    x, y = p
    draw.ellipse((x - r, y - r, x + r, y + r), fill=c if fill else white, outline=c, width=3)


def panel(x, w, label, subtitle):
    draw.rounded_rectangle((x, 229, x + w, 1214), radius=30, fill=white, outline=rule, width=2)
    text(x + 30, 292, label, 36, ink, True)
    text(x + 30, 346, subtitle, 24, muted)


def begin(sample, title):
    global draw
    image = Image.new("RGB", (W, H), pale)
    draw = ImageDraw.Draw(image)
    text(64, 53, sample["dataset"] + "    /    TRAINING EXAMPLE", 26, teal, True)
    text(62, 133, title, 53, ink, True)
    text(2335, 55, sample["clip"], 27, muted, False, "rm")
    text(2335, 112, f"Frame {sample['t']}   /   {sample['status']}", 25, muted, False, "rm")
    line((64, 194), (2335, 194))
    return image


def transform(points, box, margin=0.1):
    p = points[np.isfinite(points).all(1)]
    if not len(p):
        p = np.array([[-1, -1], [1, 1]])
    x, y, w, h = box
    mid = (p.min(0) + p.max(0)) / 2
    scale = min(np.array([w, h]) / np.maximum(np.ptp(p, axis=0), 1e-8)) / (1 + 2 * margin)
    return lambda v: np.array([x + w / 2, y + h / 2]) + (np.asarray(v) - mid) * scale


def skeleton(points, ids, observed, r=7):
    ids = set(i for i in ids if np.isfinite(points[i]).all())
    for i, j in EDGES:
        if i in ids and j in ids:
            line(points[i], points[j], color(i) if color(i) == color(j) else slate, 4)
    for i in sorted(ids):
        dot(points[i], r if i < 75 else max(4, r - 2), color(i), observed[i])


def numbered(xy, ids, box, observed):
    # Callouts are moved for readability. Each leader ends on the true location.
    ids = [i for i in ids if np.isfinite(xy[i]).all()]
    x, y, w, h = box
    if not ids:
        text(x + w / 2, y + h / 2, "No usable points", 27, muted, False, "mm")
        return
    radius = 23 if len(ids) < 30 else 22
    p = transform(xy[ids], box, 0.16)(xy)
    center = p[ids].mean(0)
    labels = []
    angles = np.arange(36) * np.pi / 18
    for i in sorted(ids, key=lambda i: np.linalg.norm(p[i] - center)):
        v = p[i] - center
        a = np.arctan2(v[1], v[0]) + angles
        rays = np.column_stack([np.cos(a), np.sin(a)])
        opt = p[i] + (np.arange(radius + 13, max(w, h), 13)[:, None, None] * rays[None]).reshape(-1, 2)
        opt = opt[
            (opt[:, 0] > x + radius)
            & (opt[:, 0] < x + w - radius)
            & (opt[:, 1] > y + radius)
            & (opt[:, 1] < y + h - radius)
        ]
        for j in ids:
            opt = opt[((opt - p[j]) ** 2).sum(1) > (radius + 12) ** 2]
        for j, pt in labels:
            opt = opt[((opt - pt) ** 2).sum(1) > (2 * radius + 6) ** 2]
        need(len(opt) > 0, "Could not place every label")
        labels.append((i, opt[0]))
    for i, pt in labels:
        line(p[i], pt, "#8FA6B4", 2)
    skeleton(p, ids, observed)
    for i, pt in labels:
        dot(pt, radius, color(i))
        text(*pt, i, 19 if i >= 100 else 23, white, True, "mm")


def plot75(s, dest):
    im = begin(s, "Pose and hand indices")
    views = [
        ("Body", "11–32", range(11, 33)),
        ("Head", "0–10", range(11)),
        ("Left hand", "33–53", range(33, 54)),
        ("Right hand", "54–74", range(54, 75)),
    ]
    for j, (label, sub, ids) in enumerate(views):
        x = 60 + j * 576
        panel(x, 551, label, sub)
        numbered(s["xy"], ids, (x + 13, 400, 525, 775), s["obs"])
    text(65, 1281, "Signer’s left", 28, teal, True)
    text(321, 1281, "Signer’s right", 28, orange, True)
    text(
        2335,
        1281,
        "Global indices start at 0. Each region is enlarged independently.",
        27,
        muted,
        False,
        "rm",
    )
    im.save(dest)


def plot_axes(pts, s, x, norm):
    valid = pts[np.isfinite(pts).all(1)]
    size = s["size"] if not norm else None
    data = np.vstack([valid, [0, 0], size if size else [0, 0]])
    lo, hi = data.min(0), data.max(0)
    f = transform(data, (x + 105, 420, 536, 570), 0.05)
    if size:
        draw.rectangle([tuple(f([0, 0])), tuple(f(size))], fill="#EDF5FA", outline=muted, width=2)
    for axis in (0, 1):
        if size:
            ticks = [0, size[axis] / 2, size[axis]]
        else:
            width = hi[axis] - lo[axis]
            pixels = abs(f(hi)[axis] - f(lo)[axis])
            target = width / max(1, min(5, pixels / (60 if axis == 0 else 48)))
            step = next(
                (v for v in [0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 50] if v >= target),
                max(width / 4, 1),
            )
            ticks = step * np.arange(np.ceil(lo[axis] / step), np.floor(hi[axis] / step) + 1)
        for t in ticks:
            t = 0.0 if abs(t) < 1e-10 else t  # Avoid a negative zero tick.
            a, b = lo.copy(), hi.copy()
            a[axis] = b[axis] = t
            line(f(a), f(b), "#99AEBE" if t == 0 else rule, 3 if t == 0 else 2)
            if axis == 0:
                text(f(b)[0], f(b)[1] + 29, f"{t:g}", 21, muted, False, "mm")
            else:
                text(f(a)[0] - 13, f(a)[1], f"{t:g}", 21, muted, False, "rm")
    skeleton(f(pts), range(len(pts)), s["obs"], 5)
    mid = pts[[11, 12]].mean(0)
    line(f(pts[11]), f(pts[12]), slate, 6)
    dot(f(mid), 11, slate)
    dot(f(mid), 5, white)
    line((x + 30, 1054), (x + 647, 1054))
    text(x + 30, 1100, "Shoulder midpoint", 24, muted)
    mid[np.abs(mid) < 0.0005] = 0
    fmt = ".1f" if size else ".3f"
    text(x + 647, 1100, f"({mid[0]:{fmt}}, {mid[1]:{fmt}})", 24, ink, True, "rm")
    text(x + 30, 1155, "Median shoulder width", 24, muted)
    text(x + 647, 1155, "1.000" if norm else f"{s['scale']:{fmt}}", 25, ink, True, "rm")


def plot_pair(s, count, dest):
    title = "75 keypoints   /   Pose and hands" if count == 75 else "128 keypoints   /   Pose, hands and face"
    im = begin(s, title)
    raw_note = "Image pixels   /   shaded frame" if s["size"] else "Stored 3D source   /   XY axes"
    if not s["size"] and np.allclose(s["raw"][[11, 12]].mean(0), 0, atol=0.0005):
        raw_note = "Source XY already centered at the shoulders"
    panel(60, 679, "Before normalization", raw_note)
    panel(763, 679, "After normalization", "Units of median shoulder width")
    panel(
        1466,
        874,
        "Head indices" if count == 75 else "Additional face indices",
        "0–10   /   Part of the pose" if count == 75 else "75–127   /   How2Sign order",
    )
    for kind, mask, x in [("raw", "obs", 60), ("xy", "use", 763)]:
        view, available = select_keypoints(s[kind][None], s[mask][None], count)
        view = view.reshape(count, 2)
        view[~available[0]] = np.nan
        plot_axes(view, s, x, kind == "xy")
    numbered(s["xy"], range(11) if count == 75 else range(75, 128), (1477, 385, 852, 798), s["obs"])
    text(65, 1281, "Signer’s left", 27, teal, True)
    text(305, 1281, "Signer’s right", 27, orange, True)
    if count == 128:
        text(568, 1281, "Face subset", 27, violet, True)
    text(
        2335,
        1281,
        "Same frame in both views. Hollow points are interpolated. Missing points are hidden.",
        25,
        muted,
        False,
        "rm",
    )
    im.save(dest)


def render(samples, folder, views):
    for i, s in enumerate(samples, 1):
        stub = f"{s['dataset']}_{i:02d}"
        s["raw"][~s["obs"]] = np.nan
        s["xy"][~s["use"]] = np.nan
        records = []
        for j in range(max(views)):
            raw, xy = s["raw"][j], s["xy"][j]
            records.append(
                dict(
                    clip=s["clip"],
                    frame=s["t"],
                    id=j,
                    name=LABELS[j],
                    source_x=raw[0],
                    source_y=raw[1],
                    x=xy[0],
                    y=xy[1],
                    available=int(s["obs"][j]),
                    usable=int(s["use"][j]),
                )
            )
        write_csv(folder / f"{stub}_coordinates.csv", records)
        plot75(s, folder / f"{stub}_numbered.png")
        for count in views:
            plot_pair(s, count, folder / f"{stub}_{count}.png")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--estsl", type=Path, default=Path("data/processed/estsl"))
    parser.add_argument("--asl", type=Path, default=Path("data/raw/asl"))
    parser.add_argument("--asl-processed", type=Path, help="Also check an existing ASL 75+53 folder")
    parser.add_argument("--datasets", nargs="+", choices=["EstSL", "ASL"], default=["EstSL", "ASL"])
    parser.add_argument(
        "--keypoints",
        type=int,
        nargs="+",
        choices=[75, 128],
        default=[75, 128],
        help="Views to draw. Auditing always covers all available points.",
    )
    parser.add_argument(
        "--samples", type=int, default=2, help="Number of example frames per dataset, 0 for CSV only"
    )
    run = os.getenv("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parser.add_argument("--output", type=Path, default=Path("dataset/verification") / run)
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("Use a nonnegative sample count.")
    folder = args.output
    for root in (args.asl, args.estsl, args.asl_processed):
        if root and folder.resolve().is_relative_to(root.resolve()):
            parser.error("Output must be outside dataset inputs")
    folder.mkdir(parents=True, exist_ok=False)
    print("Writing reports to", folder.resolve())
    reports = {}
    try:
        write_csv(folder / "keypoint_order.csv", key_map())
        for name in dict.fromkeys(args.datasets):
            report = reports[name] = dict(
                expected_how2sign_revision=REV,
                input_folder=str(args.estsl if name == "EstSL" else args.asl),
                views=args.keypoints,
                frame_index_base=0,
                keypoint_index_base=0,
                interpolation_max_gap=5,
            )
            stream = (
                estsl_inputs(args.estsl, report)
                if name == "EstSL"
                else asl_inputs(args.asl, args.asl_processed, report)
            )
            samples = audit(name, stream, args, folder, report)
            render(samples, folder, list(dict.fromkeys(args.keypoints)))
            report["figure_samples"] = [dict(clip=s["clip"], frame=s["t"]) for s in samples]
            (folder / f"{name}_summary.json").write_text(json.dumps(report, indent=2) + "\n")
        msg = [
            "Completed all requested structural checks.",
            "Only the training split supplies plotted examples.",
            "Counts use all frames, including frames outside the model's training-time limit.",
            "Available means supplied or finite. Interpolated points have separate counts.",
            "RAMPED_* is retained as a status. No confidence values were inferred.",
            "Proposed Uni-Sign point IDs are checked for consistency only.",
            "ASL handedness scores describe hand assignment. No per-point scores are assumed.",
            "Geometry checks indicate consistency. They cannot establish every anatomical identity.",
            "All flagged clips remain in the data. A review CSV is created only for flagged clips.",
        ]
        for name, r in reports.items():
            msg.extend(
                [
                    "",
                    name,
                    f"{r['clips']:,} clips and {r['frames']:,} frames",
                    f"{r['frames_all_face53']:,} frames with all 53 face positions available",
                    f"{r['frames_no_face53']:,} frames with no additional face positions available",
                    f"{r['interpolated_points']:,} interpolated point observations across 128 indices",
                    f"{r['missing_points']:,} point observations still missing after interpolation",
                    f"{r['clips_flagged']:,} clips flagged for review",
                    f"{r['clips'] - r['normalized_clips']:,} clips without a usable shoulder width",
                ]
            )
            for label, top, bottom in [
                ("Nose above shoulders", "nose_above", "nose_frames"),
                ("Left hand closer to corresponding wrist", "left_nearer", "left_frames"),
                ("Right hand closer to corresponding wrist", "right_nearer", "right_frames"),
                ("Shared pose and face coordinates", "anchor_matches", "anchor_checks"),
                ("Stored wrist-to-body distances", "wrist_matches", "wrist_checks"),
                ("Stored fingertip distances", "tip_matches", "tip_checks"),
                ("Stored eye and mouth distances", "face_matches", "face_checks"),
                ("RAMPED_* frames", "ramped_frames", "frames"),
            ]:
                if top in r:
                    a, b = r[top], r[bottom]
                    msg.append(
                        f"{label}  {a:,} / {b:,} ({100 * a / b:.2f}%)"
                        if b
                        else label + "  no eligible frames"
                    )
        (folder / "summary.txt").write_text("\n".join(msg) + "\n", encoding="utf-8")
        print("\n".join(msg))
    except Exception as exc:
        (folder / "INCOMPLETE.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
