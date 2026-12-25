#!/usr/bin/env python3
"""Make four numbered PNGs from the same training frame of each sampled clip.

Run from the project root with python scripts/plot_keypoints.py --samples 10 --seed 42.
Uses the verified processed data. No model, original videos or raw shards are needed.
"""

import argparse
import os
import random
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Use the same point IDs, edges, colors and label placement as the dataset audit.
import verify_keypoints as v

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "keypoints"
W, H = 3200, 1800
PRESENT = np.ones(128, dtype=bool)
TEXT, SUB, RULE, BG = "#102E43", "#456076", "#D2DFE6", "#F1F6F8"


def get_frame(path, row, dataset, rng):
    """Select one complete frame. Return None if the clip has no eligible frame."""
    clip = row["example_id"]
    n = int(row["frames"])
    with np.load(path, allow_pickle=False) as z:
        v.need(z["example_id"].item() == clip and z["split"].item() == "train", f"Wrong clip: {clip}")
        v.need(np.array_equal(z["face53_mp_ids"], v.FACE), f"Unexpected face order: {clip}")
        observed = np.column_stack((z["observed_mask"], z["face53_observed_mask"])).astype(bool)
        v.need(observed.shape == (n, 128), f"Unexpected mask shape: {clip}")
        if not bool(z["shoulder_normalized"].item()) or not observed.all(axis=1).any():
            return None

        xy = np.concatenate((z["xy"], z["face53_xy"]), axis=1).astype(float)
        v.need(xy.shape == (n, 128, 2), f"Unexpected XY shape: {clip}")
        eligible = observed.all(1) & np.isfinite(xy).all((1, 2))
        eligible &= np.linalg.norm(xy[:, 11] - xy[:, 12], axis=1) > 1e-6
        if not eligible.any():
            return None
        index = int(rng.choice(np.flatnonzero(eligible).tolist()))
        normalized = xy[index]
        v.need(
            np.array_equal(normalized[:75].reshape(150), z["features"][index]),
            f"Baseline differs from XY in {clip}",
        )
        scale = float(z["median_shoulder_width"].item())
        center = z["shoulder_midpoint_xy"][index].astype(float)
        v.need(np.isfinite(scale) and scale > 0 and np.isfinite(center).all(), f"Bad transform: {clip}")
        # Invert the transform recorded by add_face_keypoints.py. For ASL both
        # axes are in image-height units after aspect correction, before centering.
        before = normalized * scale + center
        units = "image height"
        method = "inverse shoulder transform"
        status = ""
        if dataset == "EstSL":
            # Use the actual stored source XY for EstSL and check against the inverse.
            original = np.concatenate(
                (z["body75_xyz"][index, :, :2], z["face_mesh_xyz"][index, v.FACE, :2])
            ).astype(float)
            v.need(
                np.allclose(before, original, rtol=1e-5, atol=2e-6),
                f"Source and normalized coordinates disagree in {clip}",
            )
            before = original
            units = "source XY units"
            method = "stored body and face XY"
            status = str(z["face_status"][index])
        v.need(np.allclose(normalized[[11, 12]].mean(0), 0, atol=2e-5), f"Shoulder center: {clip}")
        return dict(
            dataset=dataset,
            clip=clip,
            frame=index,
            frames=n,
            file=row["feature_file"],
            units=units,
            method=method,
            status=status,
            before=before,
            normalized=normalized,
            center=center,
            scale=scale,
        )


def sample(dataset, count, seed):
    folder = DATA / dataset.lower()
    manifest = folder / (dataset.lower() + "_xy_manifest.csv")
    rows = [r for r in v.csv_rows(manifest) if r["split"] == "train"]
    v.need(len({r["example_id"] for r in rows}) == len(rows), f"Duplicate IDs in {manifest}")
    rng = random.Random(f"{seed}-{dataset}")
    rng.shuffle(rows)
    chosen = []
    for row in rows:
        path = v.data_file(folder, row["feature_file"])
        frame = get_frame(path, row, dataset, rng)
        if frame is not None:
            chosen.append(frame)
            if len(chosen) == count:
                return chosen
    raise ValueError(f"{dataset}: only {len(chosen)} eligible clips for {count} samples.")


def canvas(width, height):
    image = Image.new("RGB", (width, height), BG)
    v.draw = ImageDraw.Draw(image)
    return image


def card(x, y, width, height, title, caption, ink=SUB):
    v.draw.rounded_rectangle(
        (x, y, x + width, y + height), radius=27, outline=RULE, width=2, fill="white"
    )
    v.text(x + 27, y + 51, title, 36, TEXT, True)
    v.text(x + width - 27, y + 51, caption, 27, ink, True, "rm")
    v.line((x + 26, y + 98), (x + width - 26, y + 98), RULE, 2)
    return (x + 20, y + 112, width - 40, height - 130)


def detail(xy, first, last, box, title, ink):
    inside = card(*box, title, f"{first}–{last}", ink)
    v.numbered(xy, range(first, last + 1), inside, PRESENT)


def print_value(value):
    return f"{0 if abs(value) < 0.0005 else value:.3f}"


def ticks(left, right, length, gap):
    step = (right - left) / max(1, length / gap)
    power = 10 ** np.floor(np.log10(max(step, 1e-9)))
    step = next(m * power for m in (1, 2, 2.5, 5, 10, 20) if m * power >= step)
    return step * np.arange(np.ceil(left / step), np.floor(right / step) + 1)


def full_view(s, xy, normalized):
    """Draw a true equal-aspect coordinate plot. Keep the two point counts on the same axes."""
    card(60, 222, 868, 1410, "Full pose", "XY", v.slate)
    # Use the same 128-point bounds for both views so extra points do not change the crop.
    base = s["normalized" if normalized else "before"]
    data = np.vstack([base, [0.0, 0.0]])
    lo, hi = data.min(0), data.max(0)
    area = np.array([695.0, 890.0])
    scale = np.min(area / np.maximum(hi - lo, 1e-8)) * 0.90
    center = (hi + lo) / 2
    low, high = center - area / (2 * scale), center + area / (2 * scale)

    def plot(p):
        return np.array([176, 392]) + (np.asarray(p) - low) * scale

    for axis in (0, 1):
        for t in ticks(low[axis], high[axis], area[axis], 115 if axis == 0 else 106):
            t = t if abs(t) > 1e-10 else 0
            start, end = low.copy(), high.copy()
            start[axis] = end[axis] = t
            v.line(plot(start), plot(end), "#9AAFC0" if t == 0 else "#DBE5EB", 4 if t == 0 else 2)
            if axis == 0:
                v.text(plot(end)[0], 1319, f"{t:g}", 26, SUB, False, "mm")
            else:
                v.text(156, plot(start)[1], f"{t:g}", 26, SUB, False, "rm")
    v.text(871, 355, "x", 27, SUB, True, "rm")
    v.text(155, 355, "y", 27, SUB, True, "rm")
    v.skeleton(plot(xy), range(len(xy)), PRESENT, 7)
    midpoint = xy[[11, 12]].mean(0)
    v.dot(plot(midpoint), 14, TEXT)
    v.dot(plot(midpoint), 8, "white")
    v.line((91, 1375), (897, 1375), RULE, 2)
    values = [
        ("Units", "median shoulder width" if normalized else s["units"]),
        ("Shoulder midpoint", "(" + ", ".join(map(print_value, midpoint)) + ")"),
        ("Median shoulder width", print_value(1 if normalized else s["scale"])),
    ]
    for j, (name, value) in enumerate(values):
        v.text(92, 1424 + 75 * j, name, 29, SUB)
        v.text(895, 1424 + 75 * j, value, 30, TEXT, True, "rm")


def draw_figure(s, number, count, normalized, path):
    image = canvas(W, H)
    view = "After normalization" if normalized else "Before normalization"
    xy = s["normalized" if normalized else "before"][:count]
    v.text(62, 56, f"{s['dataset']}    /    SAMPLE {number:02d}    /    TRAIN", 32, v.teal, True)
    v.text(62, 141, f"{count} keypoints   /   {view}", 62, TEXT, True)
    v.text(3138, 61, s["clip"], 32, SUB, False, "rm")
    v.text(3138, 142, f"Frame {s['frame']}   /   {s['frames']} frames in clip", 30, SUB, False, "rm")
    full_view(s, xy, normalized)
    detail(xy, 11, 32, (953, 222, 625, 1410), "Body", v.slate)
    detail(xy, 33, 53, (1603, 222, 688, 692), "Left hand", v.teal)
    detail(xy, 54, 74, (1603, 940, 688, 692), "Right hand", v.orange)
    detail(xy, 0, 10, (2316, 222, 824, 528 if count == 128 else 1410), "Head", v.slate)
    if count == 128:
        detail(xy, 75, 127, (2316, 775, 824, 857), "Additional face points", v.violet)
    v.text(62, 1710, "Signer’s left", 31, v.teal, True)
    v.text(375, 1710, "Signer’s right", 31, v.orange, True)
    if count == 128:
        v.text(720, 1710, "Additional face points", 31, v.violet, True)
    v.text(
        3138,
        1710,
        "Frame and point indices start at 0. Each numbered region has its own scale.",
        30,
        SUB,
        False,
        "rm",
    )
    image.save(path, dpi=(200, 200), compress_level=4)


def overview(collection, path):
    """A quick visual index of the sampled poses. Each row has up to five examples."""
    n = len(collection["ASL"])
    columns = min(5, n)
    lines = (n + columns - 1) // columns
    w = 470 * columns + 80
    h = 132 + len(collection) * (92 + lines * 393)
    im = canvas(w, h)
    v.text(
        48,
        57,
        "Training samples" if columns < 3 else "Training samples   /   Upper body and hands",
        38,
        TEXT,
        True,
    )
    y = 116
    for dataset, samples in collection.items():
        v.text(48, y + 32, dataset, 33, v.teal, True)
        y += 84
        for i, s in enumerate(samples):
            x = 44 + (i % columns) * 470
            row = y + (i // columns) * 393
            v.draw.rounded_rectangle(
                (x, row, x + 449, row + 371), radius=20, fill="white", outline=RULE, width=2
            )
            v.text(x + 20, row + 32, f"{i + 1:02d}", 27, TEXT, True)
            v.text(x + 426, row + 32, f"Frame {s['frame']}", 22, SUB, False, "rm")
            parts = [*range(25), *range(33, 128)]
            xy = s["normalized"]
            scale = v.transform(xy[parts], (x + 12, row + 60, 424, 297), 0.055)
            v.skeleton(scale(xy), parts, PRESENT, 4)
        y += lines * 393
    im.save(path)


def render(out, collection, seed):
    overview(collection, out / "overview.png")
    records, coordinates = [], []
    for dataset, selected in collection.items():
        folder = out / dataset
        folder.mkdir()
        for i, s in enumerate(selected, 1):
            stub = f"{dataset}_{i:02d}"
            print(f"{stub}   {s['clip']}   frame {s['frame']}", flush=True)
            for count in (75, 128):
                for normalized, suffix in [(False, "before"), (True, "normalized")]:
                    draw_figure(s, i, count, normalized, folder / f"{stub}_{count}_{suffix}.png")
            records.append(
                dict(
                    sample=stub,
                    dataset=dataset,
                    split="train",
                    seed=seed,
                    clip=s["clip"],
                    frame_index=s["frame"],
                    clip_length=s["frames"],
                    feature_file=s["file"],
                    face_status=s["status"],
                    source_units=s["units"],
                    source_method=s["method"],
                    center_x=s["center"][0],
                    center_y=s["center"][1],
                    median_shoulder_width=s["scale"],
                    selection="all 128 points observed",
                )
            )
            for j in range(128):
                x, y = s["before"][j]
                nx, ny = s["normalized"][j]
                coordinates.append(
                    dict(
                        sample=stub,
                        index=j,
                        name=v.LABELS[j],
                        face_mesh_id=v.FACE[j - 75] if j >= 75 else "",
                        before_x=x,
                        before_y=y,
                        normalized_x=nx,
                        normalized_y=ny,
                    )
                )
    v.write_csv(out / "samples.csv", records)
    v.write_csv(out / "coordinates.csv", coordinates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10, help="Training clips per dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.samples <= 100:
        parser.error("--samples must be between 1 and 100")
    run = os.getenv("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RESULTS / run
    v.need(not output.exists() and not output.is_symlink(), f"Keeping existing output at {output}")
    print("Selecting training frames with 128 observed points, one per clip.", flush=True)
    collection = {name: sample(name, args.samples, args.seed) for name in ("ASL", "EstSL")}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RESULTS) as tmp:
        folder = Path(tmp) / "plots"
        folder.mkdir()
        render(folder, collection, args.seed)
        for name in collection:
            v.need(len(list((folder / name).glob("*.png"))) == 4 * args.samples, "Missing images")
        v.need(not output.exists() and not output.is_symlink(), f"Keeping existing output at {output}")
        folder.rename(output)
    print(
        f"COMPLETE   {8 * args.samples} numbered PNGs plus overview.png, samples.csv and coordinates.csv"
    )
    print("Saved to", output)


if __name__ == "__main__":
    main()
