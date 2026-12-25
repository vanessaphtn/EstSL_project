#!/usr/bin/env python3
"""Add optional face arrays while keeping the original 150-column T5 input.

Laptop, from Dataset: python add_face_keypoints.py
Rocket, from EstSL_project: python scripts/add_face_keypoints.py --dataset asl
Verify a copied folder: python add_face_keypoints.py --verify PATH

EstSL needs NumPy. ASL also needs pandas and pyarrow. No downloads.
"""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np


# martinctl/how2sign-asl-landmarks / preprocessing_config.json
REVISION = "b542692e3102e7565800216c494a23c4a11551da"
FACE53 = [1, 2, 4, 5, 6, 14, 17, 33, 55, 61, 63, 65, 66, 70, 78, 84, 87, 88,
          91, 95, 105, 107, 133, 144, 146, 153, 158, 160, 178, 181, 263, 285,
          291, 293, 295, 296, 300, 308, 314, 317, 318, 321, 324, 334, 336, 362,
          373, 375, 380, 385, 387, 402, 405]

# Uni-Sign datasets.py, load_part_kp, face_all. Zero-based COCO-WholeBody IDs.
COCO18 = [23, 25, 27, 29, 31, 33, 35, 37, 39, 83, 84, 85, 86, 87, 88, 89, 90, 53]
# Proposed anatomical approximations using the MediaPipe face oval, inner
# lips and nose tip. Replace if the other team supplies its own conversion.
# These are NOT official RTMPose detections or a verified checkpoint input.
PROXY18 = [234, 132, 172, 150, 152, 379, 397, 361, 454,
           78, 81, 13, 311, 308, 402, 14, 178, 1]
ANCHORS = {0: 1, 1: 362, 2: 473, 3: 263, 4: 133, 5: 468, 6: 33, 9: 291, 10: 61}
COUNTS = {"estsl": {"train": 190, "val": 25, "test": 27},
          "asl": {"train": 31088, "val": 1739, "test": 2349}}
COLUMNS = ["example_id", "dataset", "feature_file", "source_pose_file", "frames",
           "feature_dim", "observed_fraction", "imputed_points", "reference_et",
           "reference_en", "split"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inside(root, relative):
    file = (root / relative).resolve()
    require(file.is_relative_to(root.resolve()), f"Path outside input folder: {relative}")
    return file


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns=None):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_mapping(dest):
    shared = [dict(face53_index=i, how2sign_index=75+i, estsl_face_mesh_id=j)
              for i, j in enumerate(FACE53)]
    write_csv(dest / "face53_mapping.csv", shared)
    proposed = []
    for i, (coco, mesh) in enumerate(zip(COCO18, PROXY18)):
        region = "jaw" if i < 9 else "inner lip" if i < 17 else "nose tip"
        proposed.append(dict(unisign_slot=i, coco_wholebody_id=coco, region=region,
                             proposed_mediapipe_id=mesh,
                             how2sign_index=75+FACE53.index(mesh) if mesh in FACE53 else "",
                             status="approximate correspondence only"))
    write_csv(dest / "unisign18_proposed.csv", proposed)


def interpolate(points, valid):
    """Fill only gaps of 1 to 5 frames, bounded on both sides by data."""
    xy = points[:, :, :2].astype(np.float64, copy=True)
    observed = valid.astype(bool) & np.isfinite(xy).all(2)
    usable = observed.copy()
    xy[~observed] = np.nan
    # Inspect original observations, so several gaps cannot be joined.
    for joint in np.flatnonzero(~observed.all(axis=0)):
        ix = np.flatnonzero(observed[:, joint])
        gap = np.diff(ix) - 1
        for k in np.flatnonzero((gap >= 1) & (gap <= 5)):
            a, b = ix[k:k+2]
            for axis in (0, 1):
                xy[a+1:b, joint, axis] = np.interp(
                    np.arange(a+1, b), [a, b], xy[[a, b], joint, axis])
            usable[a+1:b, joint] = True
    return xy, observed, usable


def normalize(points, valid):
    """Apply one frame center and one clip scale to every body and face point."""
    xy, observed, usable = interpolate(points, valid)
    both = usable[:, 11] & usable[:, 12]
    widths = np.linalg.norm(xy[both, 11] - xy[both, 12], axis=1)
    widths = widths[np.isfinite(widths) & (widths > 1e-6)]
    center = np.zeros((len(xy), 2), dtype=np.float64)
    scale = 1.0
    if len(widths):
        both_xy = (xy[both, 11] + xy[both, 12]) / 2
        for d in (0, 1):
            center[:, d] = np.interp(np.arange(len(xy)), np.flatnonzero(both), both_xy[:, d])
        scale = float(np.median(widths))
        xy = (xy - center[:, None, :]) / scale
    xy[~usable] = 0.0
    xy = xy.astype(np.float32)
    require(np.isfinite(xy).all(), "Nonfinite normalized coordinates")
    return xy, observed, usable, center, scale, bool(len(widths))


def arrays(xy, observed, usable, prefix=""):
    return {prefix+"xy": xy, prefix+"observed_mask": observed,
            prefix+"usable_mask": usable, prefix+"imputed_mask": usable & ~observed}


def prepare(points, valid, include_proxy):
    xy, observed, usable, center, scale, ok = normalize(points, valid)
    body = arrays(xy[:, :75], observed[:, :75], usable[:, :75])
    body["features"] = body["xy"].reshape(len(xy), 150)
    extra = arrays(xy[:, 75:128], observed[:, 75:128], usable[:, 75:128], "face53_")
    extra["face53_mp_ids"] = np.asarray(FACE53, dtype=np.int16)
    extra["shoulder_midpoint_xy"] = center
    extra["median_shoulder_width"] = np.asarray(scale if ok else np.nan)
    extra["shoulder_normalized"] = np.asarray(ok)
    if include_proxy:
        extra.update(arrays(xy[:, 128:], observed[:, 128:], usable[:, 128:], "face18_proxy_"))
        extra["face18_proxy_mp_ids"] = np.asarray(PROXY18, dtype=np.int16)
        extra["face18_proxy_coco_ids"] = np.asarray(COCO18, dtype=np.int16)
    return body, extra, ok


def save_clip(path, base, extra):
    """Leave every baseline field untouched, including both references."""
    require(not (base.keys() & extra.keys()), f"Face fields already exist in {path.name}")
    with path.open("xb") as f:
        np.savez_compressed(f, **base, **extra)


def check_anchors(pose, face, valid):
    """Measure agreement of nine duplicated coordinates. A check, not a proof."""
    joints, ids = list(ANCHORS), list(ANCHORS.values())
    a, b = pose[:, joints, :2], face[:, ids, :2]
    ok = np.isfinite(a).all(2) & valid[:, ids]
    match = np.isclose(a, b, atol=1e-6, rtol=1e-5).all(2) & ok
    return int(ok.sum()), int(match.sum())


def estsl(raw, prepared, dest):
    name = "estsl_xy_manifest.csv"
    rows = read_csv(prepared / name)
    require(Counter(r["split"] for r in rows) == COUNTS["estsl"], "Unexpected EstSL split counts")
    require(len({r["example_id"] for r in rows}) == len(rows), "Duplicate EstSL ID")
    sentences = {}
    audit, statuses = [], Counter()
    for i, row in enumerate(rows, 1):
        clip, n = row["example_id"], int(row["frames"])
        require(n > 0 and row["feature_file"] == f"features/{clip}.npz"
                and Path(clip).name == clip, f"Bad filename or length: {clip}")
        et = " ".join(row["reference_et"].casefold().split())
        require(et and row["reference_en"].strip(), f"Missing translation: {clip}")
        require(sentences.setdefault(et, row["split"]) == row["split"], f"Sentence leakage: {clip}")
        original = inside(raw, row["source_pose_file"])
        require(original.name == clip+"_mediapipe_points.npz", f"Raw clip ID mismatch: {clip}")
        with np.load(inside(prepared, row["feature_file"]), allow_pickle=False) as z:
            base = {k: z[k] for k in z.files}
        for k in ("example_id", "split", "reference_et", "reference_en"):
            require(base[k].item() == row[k], f"CSV / NPZ mismatch for {clip}, field {k}")

        with np.load(original, allow_pickle=False) as z:
            pose, left, right = [z[k].astype(np.float32) for k in ("pose", "left_hand", "right_hand")]
            face = z["face"]
            require(pose.shape == (n, 33, 3) and left.shape == right.shape == (n, 21, 3)
                    and face.shape == (n, 478, 3), f"Frame or landmark count differs: {clip}")
            metadata = {k: z[k] for k in ("source_frame_id", "fps", "face_status",
                        "shoulder_center_m", "cam_int", "image_wh") if k in z.files}
        for field in ("source_frame_id", "face_status"):
            if field in metadata:
                require(metadata[field].shape == (n,), f"Invalid {field} in {clip}")
        if "face_status" in metadata:
            statuses.update(metadata["face_status"].astype(str).tolist())
        body = np.concatenate([pose, left, right], axis=1)
        available = np.isfinite(face).all(2)
        # Exclude an entirely zero-filled mesh frame from the usable face mask.
        available[~np.any(np.isfinite(face) & (face != 0), axis=(1, 2))] = False
        ids = FACE53 + PROXY18
        pts = np.concatenate([body, face[:, ids]], axis=1)
        valid = np.concatenate([np.isfinite(body).all(2), available[:, ids]], axis=1)
        calculated, extra, ok = prepare(pts, valid, True)
        require(ok, f"No usable shoulder width in EstSL source: {clip}")
        for key, value in calculated.items():
            same = (np.allclose(base[key], value, atol=1e-6, rtol=1e-5)
                    if key in ("xy", "features") else np.array_equal(base[key], value))
            require(same and base[key].shape == value.shape, f"Wrong source or baseline: {clip}, {key}")
        # Keep the original mesh to support future changes to the proposed mapping.
        extra.update(metadata)
        extra.update(face_mesh_xyz=face, body75_xyz=body)
        tested, matched = check_anchors(pose, face, available)
        audit.append(dict(example_id=clip, frames=n, anchor_checks=tested,
                          anchor_matches=matched, frames_without_face=int((~available.any(1)).sum()),
                          face53_available=int(extra["face53_observed_mask"].sum())))
        path = dest / row["feature_file"]
        save_clip(path, base, extra)
        with np.load(path, allow_pickle=False) as z:
            for k, old in {**base, **extra}.items():
                new = z[k]
                require(old.dtype == new.dtype and old.shape == new.shape
                        and old.tobytes() == new.tobytes(), f"Write verification failed for {clip}, {k}")
        if i % 25 == 0:
            print(f"Verified {i}/{len(rows)} EstSL clips", flush=True)

    require(len(sentences) == 171, "Expected 171 distinct Estonian sentences")
    shutil.copyfile(prepared / name, dest / name)
    require((dest / name).read_bytes() == (prepared / name).read_bytes(), "Manifest copy failed")
    write_csv(dest / "face_audit.csv", audit)
    flagged = [a for a in audit if not a["anchor_checks"] or a["anchor_matches"] != a["anchor_checks"]
               or a["frames_without_face"] > 0]
    if flagged:
        print(f"Review {len(flagged)} clips in face_audit.csv before using face inputs.")
    return dict(clips=len(rows), frames=sum(int(r["frames"]) for r in rows),
                distinct_sentences=len(sentences), anchor_checks=sum(a["anchor_checks"] for a in audit),
                anchor_matches=sum(a["anchor_matches"] for a in audit),
                clips_to_review=len(flagged), face_status_counts=dict(statuses))


def asl(raw, dest):
    """Build the same 75+53 layout directly from all How2Sign shards."""
    import pandas as pd
    cfg = json.loads((raw / "preprocessing_config.json").read_text(encoding="utf-8-sig"))
    blocks = [(b["name"], b["start"], b["end"]) for b in cfg["landmark_blocks"]]
    require(blocks == [("pose", 0, 33), ("left_hand", 33, 54),
                       ("right_hand", 54, 75), ("face_asl", 75, 128)], "Unexpected ASL layout")
    require(cfg["asl_face_landmarks"] == FACE53, "How2Sign face IDs or their order have changed")
    table = pd.read_parquet(raw / "metadata.parquet")
    require(Counter(table.split) == COUNTS["asl"] and table.shard_file.nunique() == 2534,
            "Check the How2Sign revision and splits")
    require(table.sample_key.is_unique and table.sentence_name.is_unique, "Duplicate ASL ID")
    require(table.sentence.fillna("").str.strip().ne("").all(), "Missing English sentence")
    rows, issues = [], []
    groups = table.groupby("shard_file", sort=False)
    for i, (shard, group) in enumerate(groups, 1):
        with np.load(inside(raw, shard), allow_pickle=False) as z:
            for row in group.itertuples(index=False):
                clip, n = row.sentence_name, int(row.n_frames)
                require(Path(clip).name == clip and clip and n > 0, f"Bad ID or length: {clip}")
                points = z[row.sample_key+"__landmarks_image"].astype(np.float64)
                valid = z[row.sample_key+"__valid_mask"]
                require(points.shape == (n, 128, 3) and valid.shape == (n, 128),
                        f"Unexpected ASL shape: {clip}")
                require(row.frame_width > 0 and row.frame_height > 0, f"Missing image size: {clip}")
                points[:, :, 0] *= row.frame_width / row.frame_height
                base, extra, ok = prepare(points, valid, False)
                if not ok:
                    issues.append(dict(example_id=clip, split=row.split,
                                       reason="No usable shoulder width. Kept aspect-corrected XY."))
                base.update(example_id=clip, reference_et="", reference_en=row.sentence, split=row.split)
                rel = "features/"+clip+".npz"
                save_clip(dest / rel, base, extra)
                rows.append(dict(example_id=clip, dataset="ASL", feature_file=rel, source_pose_file=shard,
                                 frames=n, feature_dim=150, observed_fraction=f'{base["observed_mask"].mean():.6f}',
                                 imputed_points=int(base["imputed_mask"].sum()), reference_et="",
                                 reference_en=row.sentence, split=row.split))
        if i == 1 or i % 100 == 0:
            print(f"Shard {i}/{len(groups)}. Prepared {len(rows):,} clips.", flush=True)
    require(len(rows) == len(table), "Incomplete ASL output")
    write_csv(dest / "asl_xy_manifest.csv", rows, COLUMNS)
    if issues:
        write_csv(dest / "normalization_issues.csv", issues)
        print(f"Review {len(issues)} unscaled clips in normalization_issues.csv.")
    return dict(clips=len(rows), frames=int(table.n_frames.sum()), unscaled_clips=len(issues))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(folder):
    expected = json.loads((folder / "checksums.json").read_text())
    summary = json.loads((folder / "face_summary.json").read_text())
    require(len([p for p in expected if p.startswith("features/")]) == summary["clips"],
            "Expected clip count differs from checksums")
    for rel, value in expected.items():
        require(digest(inside(folder, rel)) == value, f"Copy differs for {rel}")
    require(len(list((folder / "features").glob("*.npz"))) == summary["clips"], "Unexpected clip count")
    print(f'VERIFIED {summary["clips"]:,} clips and associated files in {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["estsl", "asl"], default="estsl")
    parser.add_argument("--raw", type=Path, help="Full Data for EstSL or data/raw/asl for How2Sign")
    parser.add_argument("--prepared", type=Path, default=Path("EstSL_XY_Updated"),
                        help="Folder with the updated EstSL manifest and features")
    parser.add_argument("--output", type=Path, help="A new folder. Existing folders are protected.")
    parser.add_argument("--verify", type=Path, help="Verify an uploaded folder and stop")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        return
    local = args.dataset == "estsl"
    raw = args.raw or Path("Full Data" if local else "data/raw/asl")
    target = args.output or Path("EstSL_XY_WithFace" if local else "data/processed/asl_with_face")
    require(raw.is_dir(), f"Missing source directory: {raw.resolve()}")
    require(not target.exists() and not target.is_symlink(),
            f"Keeping {target} intact. Choose a new --output folder.")
    require(not target.resolve().is_relative_to(raw.resolve()), "Output must be outside raw files")
    if local:
        require(not target.resolve().is_relative_to(args.prepared.resolve()), "Use a separate output folder")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "complete"
        (dest / "features").mkdir(parents=True)
        summary = estsl(raw, args.prepared, dest) if local else asl(raw, dest)
        write_mapping(dest)
        summary.update(dataset=args.dataset, splits=COUNTS[args.dataset], how2sign_revision=REVISION,
                       baseline="features: 150 XY values, unchanged model input",
                       shared="face53_xy: 53 XY pairs, ordered as How2Sign indices 75 through 127",
                       availability="Finite EstSL data or valid How2Sign detections. No detector confidence inferred.",
                       proxy="EstSL only: approximate MediaPipe correspondences, no RTMPose confidence scores",
                       proxy_overlap_with_face53=sorted(set(PROXY18) & set(FACE53)))
        (dest / "face_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
        files = sorted(f for f in dest.rglob("*") if f.is_file())
        require(len(list((dest / "features").glob("*.npz"))) == summary["clips"], "Incomplete output")
        hashes = {f.relative_to(dest).as_posix(): digest(f) for f in files}
        (dest / "checksums.json").write_text(json.dumps(hashes, indent=2)+"\n", encoding="utf-8")
        require(not target.exists() and not target.is_symlink(), "Output directory appeared during preparation")
        dest.rename(target)
    print(json.dumps(summary, indent=2))
    print("SAVED", target.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, ImportError) as error:
        raise SystemExit(f"Stopped: {error}")
