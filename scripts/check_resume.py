"""Check whether restarting from latest.pt reproduces uninterrupted training.

Run from the repository root with python -m scripts.check_resume.
Only the check's temporary directory contains training checkpoints.
"""

import argparse
import csv
import os
import sys
import tempfile
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"train_time_seconds", "validation_time_seconds", "peak_gpu_allocated_gib"}


def worker(root, phase, device):
    """Use the project's normal training CLI in a separate process for each phase."""
    import torch

    from scripts import train
    from src import training

    torch.use_deterministic_algorithms(True)
    # Redirect new outputs to private scratch space. Read models and clips in place.
    train.ROOT = root
    if phase == "resume":
        sys.argv = ["train", "resume", str(root / "results" / "restart")]
        train.main()
        return

    sys.argv = [
        "train", "run", "--device", device,
        "--run-name", phase,
        "--models-dir", str(ROOT / "models"),
        "--data-root", str(ROOT / "data" / "processed"),
        "--dataset", "estsl", "--target-language", "en",
        "--model", "t5-v1_1-base", "--keypoints", "75",
        "--max-steps", "3", "--batch-size", "4", "--micro-batch-size", "2",
        "--optimizer", "adafactor", "--pose-lr", "1e-5", "--t5-lr", "1e-5",
        "--schedule", "linear", "--seed", "42",
        "--eval-every", "1", "--val-limit", "4", "--val-batch-size", "2",
        "--beams", "1", "--max-new-tokens", "12", "--best-metric", "chrF",
        "--log-every", "1",
    ]
    if phase == "continuous":
        train.main()
        return

    # The trainer writes latest.pt before it writes the history. Stop only after both.
    write_history = training.write_history

    def stop_after_save(folder, rows):
        write_history(folder, rows)
        if rows[-1]["global_step"] == 1:
            print("Controlled stop after saving step 1", flush=True)
            raise SystemExit(0)

    with patch.object(training, "write_history", stop_after_save):
        train.main()
    raise RuntimeError("The controlled stop did not occur")


def read_history(folder, steps):
    with (folder / "training_history.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["global_step"]) for r in rows] != steps:
        raise RuntimeError(f"Expected validation steps {steps} in {folder.name}")
    return [{k: v for k, v in row.items() if k not in SKIP} for row in rows]


def compare(left, right, path):
    """Check all tensor values and nested optimizer fields, reporting the first mismatch."""
    import torch

    if type(left) is not type(right):
        raise ValueError(f"Different types at {path}")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"Different keys at {path}")
        for key in left:
            compare(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError(f"Different lengths at {path}")
        for index, (a, b) in enumerate(zip(left, right)):
            compare(a, b, f"{path}[{index}]")
    elif isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or not torch.equal(left, right):
            raise ValueError(f"Different tensor at {path}")
    elif left != right:
        raise ValueError(f"Mismatch at {path}: {left} vs {right}")


def check_outputs(root, report):
    import torch

    folders = [root / "results" / name for name in ("continuous", "restart")]
    tables = [read_history(folder, [1, 2, 3]) for folder in folders]
    with (report / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run", *tables[0][0]])
        writer.writeheader()
        for folder, rows in zip(folders, tables):
            for row in rows:
                writer.writerow({"run": folder.name, **row})
    compare(*tables, "history")
    print("PASS training and validation history for steps 1, 2, 3")

    def load_pair(filename):
        return [
            torch.load(folder / "checkpoints" / filename, weights_only=True, map_location="cpu")
            for folder in folders
        ]

    left, right = load_pair("latest.pt")
    if left["step"] != 3 or right["step"] != 3 or not left["optimizer"]["state"]:
        raise RuntimeError("Missing final step or optimizer state")
    for field in ("model_state", "optimizer", "rng", "cuda_rng"):
        compare(left[field], right[field], field)
        print(f"PASS {field}" if left[field] is not None else f"Skipped {field} on CPU")
    for field in ("step", "best", "best_step", "stale", "stopped", "loss_sum", "tokens"):
        compare(left["state"][field], right["state"][field], field)
    del left, right
    compare(*load_pair("best.pt"), "best.pt")
    print("PASS best checkpoint and training counters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    job = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    report = ROOT / "results" / "resume_check" / job
    report.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(f"Restart verification only. Report folder {report}", flush=True)

    # Discard only temporary files created by this check. Existing runs are never opened.
    with tempfile.TemporaryDirectory(dir=report, prefix="scratch-") as temp:
        root = Path(temp)
        for phase in ("continuous", "restart", "resume"):
            print(f"Starting phase {phase}", flush=True)
            child = get_context("spawn").Process(target=worker, args=(root, phase, args.device))
            child.start()
            child.join()
            if child.exitcode != 0:
                raise RuntimeError(f"{phase} exited with code {child.exitcode}")
            if phase == "restart":
                folder = root / "results" / "restart"
                read_history(folder, [1])
                if not (folder / "checkpoints" / "latest.pt").is_file():
                    raise RuntimeError("Step 1 checkpoint missing")
        check_outputs(root, report)
    print("RESUME CHECK PASSED")


if __name__ == "__main__":
    main()
