#!/usr/bin/env python3
"""Read-only comparison of our two processed datasets with Uni-Sign's input order.

Run from the project root. This reuses scripts/verify_keypoints.py to check
source data against processed clips. No weights, downloads or training.
"""

import argparse
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import verify_keypoints as v

# Zero-based indices from load_part_kp, including the nose at the END.
# https://github.com/ZechengLi19/Uni-Sign/blob/eed438bcb49e30405cd6ccdfcccca330c134e830/datasets.py#L18-L75
# Each stream gives its COCO-WholeBody IDs followed by the proposed source IDs.
# The first three streams index the shared 75 points. The face uses mesh IDs.
STREAMS = {
    "body": ([0, 3, 4, 5, 6, 7, 8, 9, 10], [0, 7, 8, 11, 12, 13, 14, 15, 16]),
    "left": (list(range(91, 112)), list(range(33, 54))),
    "right": (list(range(112, 133)), list(range(54, 75))),
    "face_all": (
        [23, 25, 27, 29, 31, 33, 35, 37, 39, 83, 84, 85, 86, 87, 88, 89, 90, 53],
        [234, 132, 172, 150, 152, 379, 397, 361, 454, 78, 81, 13, 311, 308, 402, 14, 178, 1],
    ),
}
COCO, MESH = STREAMS["face_all"]
FACE_NAMES = (
    ["jaw contour"] * 4
    + ["chin"]
    + ["jaw contour"] * 4
    + ["inner lip corner"]
    + ["upper inner lip"] * 3
    + ["inner lip corner"]
    + ["lower inner lip"] * 3
    + ["nose tip"]
)
DATA = Path("data/processed")
RAW_ASL = Path("data/raw/asl")


def mapping():
    """One row per Uni-Sign input position. Blank ASL indices mean absent."""
    rows = []
    for stream, (coco_ids, source_ids) in STREAMS.items():
        for slot, (coco, source) in enumerate(zip(coco_ids, source_ids, strict=True)):
            face = stream == "face_all"
            if face:
                shared_index = 75 + v.FACE.index(source) if source in v.FACE else ""
                asl_field = "face53_xy" if shared_index != "" else "absent"
                asl_index = v.FACE.index(source) if source in v.FACE else ""
            else:
                shared_index, asl_field, asl_index = source, "xy", source
            rows.append(
                dict(
                    stream=stream,
                    slot=slot,
                    coco_wholebody_id=coco,
                    point=FACE_NAMES[slot] if face else v.LABELS[source],
                    correspondence="approximate face match" if face else "anatomical label",
                    estsl_source="face_mesh_xyz" if face else "body75_xyz",
                    estsl_source_index=source,
                    estsl_xy_field="face18_proxy_xy" if face else "xy",
                    estsl_xy_index=slot if face else source,
                    asl_128_index=shared_index,
                    asl_xy_field=asl_field,
                    asl_xy_index=asl_index,
                )
            )
    v.need(len(rows) == len({p["coco_wholebody_id"] for p in rows}) == 69, "Invalid Uni-Sign mapping")
    return rows


def inventory(folder, name):
    rows = v.csv_rows(folder / f"{name.lower()}_xy_manifest.csv")
    v.need(Counter(r["split"] for r in rows) == v.SPLITS[name], f"{name} split counts differ")
    indexed = {r["example_id"]: r for r in rows}
    v.need(len(rows) == len(indexed), f"{name} duplicate IDs")
    for clip, row in indexed.items():
        v.need(
            Path(clip).name == clip and row["feature_file"] == f"features/{clip}.npz",
            f"{name} unexpected feature path for {clip}",
        )
        v.need(int(row["feature_dim"]) == 150, f"{clip} baseline width")
    files = {f.stem for f in (folder / "features").glob("*.npz")}
    v.need(set(indexed) == files, f"{name} manifest does not match the NPZ files")
    face = v.csv_rows(folder / "face53_mapping.csv")
    actual = [
        (int(r["face53_index"]), int(r["how2sign_index"]), int(r["estsl_face_mesh_id"])) for r in face
    ]
    v.need(actual == [(i, 75 + i, m) for i, m in enumerate(v.FACE)], f"{name} face53 order")
    return indexed


def estsl_face(path, n):
    # The earlier verifier recomputes all 18 XY pairs and masks from the full
    # mesh. Also compare each file against the fixed IDs above, independently
    # of the proposed order written in its accompanying CSV.
    with np.load(path, allow_pickle=False) as z:
        v.need(np.array_equal(z["face18_proxy_coco_ids"], COCO), f"{path} COCO order")
        v.need(np.array_equal(z["face18_proxy_mp_ids"], MESH), f"{path} mesh order")
        v.need(z["face18_proxy_xy"].shape == (n, 18, 2), f"{path} face shape")
        obs = z["face18_proxy_observed_mask"]
        use = z["face18_proxy_usable_mask"]
        raw = z["face_mesh_xyz"][:, MESH, :]
        v.need(obs.shape == use.shape == (n, 18), f"{path} mask shape")
        v.need(np.isfinite(raw[obs]).all(), f"{path} nonfinite supplied face data")
        return obs, use, raw[:, :, :2]


def face_geometry(raw, supplied, face_slots):
    """Compare only present endpoints. Head turns can change the result."""
    columns = {slot: i for i, slot in enumerate(face_slots)}
    diagnostics = {}
    for label, a, b, axis in (
        ("jaw_order_x", 0, 8, 0),
        ("lip_corners_order_x", 9, 13, 0),
        ("upper_lip_above_lower", 11, 15, 1),
        ("nose_above_chin", 17, 4, 1),
    ):
        trials = matches = ""
        if a in columns and b in columns:
            i, j = columns[a], columns[b]
            valid = supplied[:, i] & supplied[:, j]
            trials = int(valid.sum())
            matches = int((raw[valid, i, axis] < raw[valid, j, axis]).sum())
        diagnostics[label + "_checks"] = trials
        diagnostics[label + "_matches"] = matches
    return diagnostics


def audit(name, points, output):
    folder = DATA / name.lower()
    manifest = inventory(folder, name)
    # ASL reads all raw shards and independently compares XY and masks to the
    # processed data. EstSL checks checksums and reselects from the full mesh.
    est = name == "EstSL"
    samples = v.estsl_inputs(folder, {}) if est else v.asl_inputs(RAW_ASL, folder, {})
    present = np.array([est or p["asl_128_index"] != "" for p in points])
    indices = [p["asl_128_index"] for p in points if p["asl_128_index"] != ""]
    shared = [p["asl_128_index"] for p in points if p["stream"] != "face_all"]
    v.need(len(shared) == 51 and present.sum() == (69 if est else 57), "Unexpected layout")
    # Keep absent columns out of the computation. They never become zero poses.
    count = int(present.sum())
    face_slots = np.flatnonzero(present[51:])
    totals = {s: np.zeros((count, 4), dtype=np.int64) for s in ("train", "val", "test", "all")}
    frames = Counter()
    clips = []
    checks = Counter()
    for clip, split, raw, norm, obs, use, scale, status, info, size in samples:
        row = manifest.pop(clip)
        n = len(raw)
        v.need(n == int(row["frames"]) and split == row["split"], f"{clip} frames or split")
        if est:
            fo, fu, face_xy = estsl_face(v.data_file(folder, row["feature_file"]), n)
            supplied = np.column_stack((obs[:, shared], fo))
            usable = np.column_stack((use[:, shared], fu))
            original = np.concatenate((raw[:, shared], face_xy), axis=1)
        else:
            supplied, usable = obs[:, indices], use[:, indices]
            original = raw[:, indices]
            for group in ("wrist", "tip", "face"):
                tests, matches = info[group + "_checks"], info[group + "_matches"]
                v.need(tests == matches, f"{clip} stored {group} distances differ")
                checks[group] += tests
        v.need(supplied.shape == usable.shape == (n, count), f"{clip} mapped mask shape")
        v.need(not (supplied & ~usable).any(), f"{clip} inconsistent availability")
        # A supplied zero pair in the original coordinates is a diagnostic.
        # The special zero after centering a wrist or nose is not used here.
        zeros = (original == 0).all(2) & supplied
        filled = usable & ~supplied
        stats = np.stack([mask.sum(0) for mask in (supplied, filled, ~usable, zeros)], axis=1)
        for group in (split, "all"):
            frames[group] += n
            totals[group] += stats
        clips.append(
            dict(
                dataset=name,
                example_id=clip,
                split=split,
                frames=n,
                mapped_slots=count,
                frames_all_mapped_supplied=int(supplied.all(1).sum()),
                frames_all_mapped_usable=int(usable.all(1).sum()),
                frames_all_69_usable=int(usable.all(1).sum()) if count == 69 else 0,
                face_slots=count - 51,
                frames_all_mapped_face_supplied=int(supplied[:, 51:].all(1).sum()),
                frames_all_mapped_face_usable=int(usable[:, 51:].all(1).sum()),
                interpolated_points=int(filled.sum()),
                missing_mapped_points=int((~usable).sum()),
                supplied_zero_points=int(zeros.sum()),
                ramped_frames=info.get("ramped_frames", ""),
                **face_geometry(original[:, 51:], supplied[:, 51:], face_slots),
            )
        )
    v.need(not manifest and clips, f"Incomplete {name} scan")
    if not est:
        v.need(all(checks[g] > 0 for g in ("wrist", "tip", "face")), "No ASL geometry evidence")
    by_point = []
    for split, matrix in totals.items():
        v.need(np.all(matrix[:, :3].sum(1) == frames[split]), f"{name} count mismatch in {split}")
        mapped = iter(matrix)
        for p, available in zip(points, present, strict=True):
            counts = next(mapped).tolist() if available else [""] * 4
            by_point.append(
                dict(
                    dataset=name,
                    split=split,
                    stream=p["stream"],
                    slot=p["slot"],
                    coco_wholebody_id=p["coco_wholebody_id"],
                    point=p["point"],
                    layout="mapped" if available else "absent",
                    frames=frames[split],
                    supplied=counts[0],
                    interpolated=counts[1],
                    missing_after_fill=counts[2],
                    supplied_zero_points=counts[3],
                )
            )
    v.write_csv(output / f"{name}_points.csv", by_point)
    v.write_csv(output / f"{name}_clips.csv", clips)

    def total(field):
        return sum(row[field] for row in clips)

    face_counts = totals["all"][51:].sum(0)
    lines = [
        f"{name}   {len(clips):,} clips   {frames['all']:,} frames",
        f"Mapped positions   {count}/69   Face   {count - 51}/18",
        f"Frames with all {count - 51} mapped face points supplied   {total('frames_all_mapped_face_supplied'):,}",
        f"Mapped face observations   supplied {face_counts[0]:,}   interpolated {face_counts[1]:,}   still missing {face_counts[2]:,}",
        f"Frames with all {count} mapped positions usable   {total('frames_all_mapped_usable'):,}",
        f"Supplied zero points to review   {total('supplied_zero_points'):,}",
    ]
    if est:
        lines.append(f"RAMPED frames retained   {total('ramped_frames'):,}")
    else:
        missing = [str(p["estsl_source_index"]) for p in points if p["asl_128_index"] == ""]
        lines.append("Absent MediaPipe mesh IDs   " + ", ".join(missing))
        lines.append("Frames with all 69 positions usable   0 (12 positions absent from this layout)")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("both", "asl", "estsl"), default="both")
    parser.add_argument(
        "--mapping-only", action="store_true", help="Write the proposed table without scanning data"
    )
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = Path("dataset/verification") / f"unisign-{job}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Reports in {output}", flush=True)
    points = mapping()
    v.write_csv(output / "unisign_mapping.csv", points)
    if args.mapping_only:
        print("Mapping only. No dataset was checked.")
        return
    lines = []
    for dataset in ("EstSL", "ASL"):
        if args.dataset in ("both", dataset.lower()):
            print(f"Checking {dataset} against the original data.", flush=True)
            lines.extend(audit(dataset, points, output))
    lines += [
        "Absent means a position is not stored. A blank count means not applicable.",
        "Supplied means available in the source. Usable also includes short interpolated gaps.",
        "The face mapping is approximate. No RTMPose confidence scores were inferred.",
        "This checks data layout and coverage only. No model was loaded.",
        "UNI-SIGN DATA CHECK COMPLETE",
    ]
    report = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
