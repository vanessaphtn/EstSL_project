"""Plan, run or resume a single-device ASL / EstSL experiment from the project root."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import sacrebleu
import torch
import transformers

from src.dataset import DATA, LANGUAGES, ROOT
from src.optimization import add_optimization_arguments, build_optimizer, make_plan
from src.pose_model import PoseConfig, add_model_arguments, build_model
from src.training import LOG, METRICS, load_weights, train


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    resume = commands.add_parser("resume", help="Continue a saved run using its original options")
    resume.add_argument("folder", type=Path, help="Existing results directory with config.json")
    for action, description in (
        ("plan", "CPU configuration check, no updates"),
        ("run", "Start a new training or fine-tuning run"),
    ):
        p = commands.add_parser(
            action,
            help=description,
            description=description,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        add_model_arguments(p)
        add_optimization_arguments(p)
        data = p.add_argument_group("Data and initialization")
        data.add_argument("--dataset", choices=("asl", "estsl", "both"), default="asl")
        data.add_argument("--target-language", choices=LANGUAGES, default="en")
        data.add_argument(
            "--estsl-share", type=float, help="Fraction of joint training draws from EstSL"
        )
        data.add_argument("--seed", type=int, default=42)
        data.add_argument("--workers", type=int, default=0)
        data.add_argument(
            "--init-from", help="New run from a Step 12 checkpoint. Uses fresh optimizer state"
        )
        data.add_argument("--models-dir", default=str(ROOT / "models"))
        data.add_argument("--data-root", default=str(DATA))
        val = p.add_argument_group("Validation and checkpoints")
        val.add_argument("--best-metric", choices=METRICS, default="BLEU-4")
        val.add_argument(
            "--select-on", choices=("asl", "estsl"), help="Default EstSL for joint training"
        )
        val.add_argument(
            "--eval-every", type=int, default=0, help="Updates between checks, 0 for each epoch"
        )
        val.add_argument("--val-batch-size", type=int, default=4)
        val.add_argument("--max-new-tokens", type=int, help="Default is --max-target-tokens")
        val.add_argument(
            "--val-limit", type=int, help="Limit validation clips for a software test only"
        )
        val.add_argument(
            "--patience", type=int, default=0, help="Unimproved checks until stop, 0 disables"
        )
        val.add_argument(
            "--save-every", type=int, default=250, help="Extra resume saves in updates, 0 disables"
        )
        p.add_argument("--log-every", type=int, default=25)
        p.add_argument("--run-name", help="New folder name inside results")
        p.add_argument(
            "--device",
            choices=("cuda", "cpu"),
            default="cuda",
            help="Training device. Plans use CPU",
        )
    args = parser.parse_args()
    action = vars(args).pop("command")
    if action == "resume":
        folder = args.folder.resolve()
        saved = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if saved.get("purpose") != "training":
            parser.error("Provide a training run folder, not a plan")
        return action, argparse.Namespace(**saved["arguments"]), folder
    if args.target_language == "et" and args.dataset != "estsl":
        parser.error("Use --dataset estsl with --target-language et")
    if args.target_language != "en" and args.model != "mt5-base":
        parser.error("Choose --model mt5-base for native or Estonian targets")
    if args.estsl_share is not None and (args.dataset != "both" or not 0 < args.estsl_share < 1):
        parser.error("--estsl-share requires --dataset both and a value between 0 and 1")
    if args.select_on is None:
        args.select_on = "estsl" if args.dataset == "both" else args.dataset
    if args.dataset != "both" and args.select_on != args.dataset:
        parser.error("--select-on must name a dataset included in this run")
    if min(args.patience, args.workers, args.eval_every, args.save_every, args.seed) < 0:
        parser.error("Negative counters are invalid")
    if min(args.log_every, args.val_batch_size) < 1 or any(
        x is not None and x < 1 for x in (args.val_limit, args.max_new_tokens)
    ):
        parser.error("Validation sizes, generation length and logging interval must be positive")
    name = args.run_name
    if name is not None and (not name or name.startswith(".") or Path(name).name != name):
        parser.error("Use a single visible folder name for --run-name")
    if action == "plan":
        name = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        return action, args, ROOT / "results" / "training_check" / name
    if name is None:
        name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-{args.dataset}-{args.model}"
    return action, args, ROOT / "results" / name


def data_loaders(args, model_config, tokenizer):
    options = {
        "root": args.data_root,
        "seed": args.seed,
        "shuffle": False,
        "target_language": args.target_language,
    }
    loader = model_config.loader(tokenizer, dataset=args.dataset, split="train", **options)
    names = ("asl", "estsl") if args.dataset == "both" else (args.dataset,)
    val = {
        name: model_config.loader(
            tokenizer,
            dataset=name,
            split="val",
            batch_size=args.val_batch_size,
            workers=args.workers,
            **options,
        )
        for name in names
    }
    return loader, val


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare(action, args, folder):
    preview = action == "plan"
    resume = action == "resume"
    torch.manual_seed(args.seed)
    settings = PoseConfig.from_args(args)
    device = "cpu" if preview else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Training needs a GPU allocation or explicit --device cpu")
    if device == "cuda" and args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU lacks BF16 support. Use --precision fp32")
    LOG.info("Mode %s. Folder %s", action, folder)
    if device == "cuda":
        LOG.info("GPU %s", torch.cuda.get_device_name())
    if preview:
        LOG.info("CPU plan only. No training or validation scores.")
    model, tokenizer = build_model(settings, args.models_dir)
    loader, validation = data_loaders(args, settings, tokenizer)
    plan = make_plan(args, len(loader.dataset))
    if args.estsl_share is not None:
        n = round(args.estsl_share * len(loader.dataset))
        if not 0 < n < len(loader.dataset):
            raise ValueError("The chosen fraction rounds to an empty source")
        plan["estsl_draws_per_epoch"] = n
    if args.init_from and not resume:
        load_weights(model, args.init_from)
    if args.freeze_projection and not args.init_from:
        LOG.warning("The frozen projection was randomly initialized")
    if args.val_limit:
        LOG.warning(
            "Limited validation for debugging. Do not report these metrics as full results."
        )
    if args.gradient_checkpointing:
        model.t5.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.to(device)
    optimizer = build_optimizer(model, args)
    active = {g["name"]: sum(p.numel() for p in g["params"]) for g in optimizer.param_groups}
    if sum(active.values()) != model.parameter_counts()["total"]["trainable"]:
        raise RuntimeError("Optimizer parameter count does not match the model")
    manifests = {}
    for name in validation:
        path = Path(args.data_root) / name / f"{name}_xy_manifest.csv"
        manifests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = {
        "purpose": "plan" if preview else "training",
        "arguments": vars(args),
        "device": device,
        "architecture": asdict(settings),
        "plan": plan,
        "trainable": active,
        "validation_examples": {k: len(v.dataset) for k, v in validation.items()},
        "manifest_sha256": manifests,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "sacrebleu": sacrebleu.__version__,
        "git_commit": git_revision(),
    }
    config = json.loads(json.dumps(config))  # Keep tuples and lists consistent on resume.
    LOG.info(
        "%s, %d keypoints, %s. Trainable parameters %s",
        settings.model,
        settings.keypoints,
        settings.projection,
        f"{sum(active.values()):,}",
    )
    LOG.info(
        "Train clips %d. Validation clips %s", len(loader.dataset), config["validation_examples"]
    )
    LOG.info(
        "Effective batch %d, micro-batch %d, up to %d backward passes per update",
        args.batch_size,
        plan["micro_batch_size"],
        plan["accumulation_steps"],
    )
    LOG.info(
        "Updates per epoch %d. Total updates %d", plan["updates_per_epoch"], plan["total_updates"]
    )
    LOG.info(
        "Optimizer %s. Projection LR %g. T5 LR %g. Schedule %s",
        args.optimizer,
        args.pose_lr,
        args.t5_lr,
        args.schedule,
    )
    LOG.info("Select best by validation %s on %s", args.best_metric, args.select_on)
    path = folder / "config.json"
    if resume:
        saved = json.loads(path.read_text(encoding="utf-8"))
        # README-only commits should not prevent a restart.
        if saved["git_commit"] != config["git_commit"]:
            LOG.warning(
                "Git revision changed from %s to %s. Check code compatibility.",
                saved["git_commit"],
                config["git_commit"],
            )
        config["git_commit"] = saved["git_commit"]
        if config != saved:
            raise ValueError(
                "Run settings, package versions or manifests changed since the checkpoint"
            )
    else:
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if preview:
        LOG.info("TRAINING PLAN CHECK COMPLETE")
        return
    (folder / "checkpoints").mkdir(exist_ok=True)
    train(model, tokenizer, optimizer, loader, validation, args, folder, config, resume)


def main():
    action, args, folder = arguments()
    if action != "resume":
        folder.mkdir(parents=True, exist_ok=False)
    with (folder / "training.log").open("a", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
        handlers = [logging.StreamHandler(sys.stdout), logging.StreamHandler(log)]
        for handler in handlers:
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            LOG.addHandler(handler)
        try:
            prepare(action, args, folder)
        except Exception:
            LOG.exception("Job failed")
            raise
        finally:
            for handler in handlers:
                LOG.removeHandler(handler)
                handler.close()


if __name__ == "__main__":
    main()
