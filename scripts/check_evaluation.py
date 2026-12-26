"""Step 11. Verify scoring on small validation samples without training."""

import argparse
import json
import math
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import sacrebleu
import torch
import transformers

from src.dataset import DATA, LANGUAGES, POSE_MODES, ROOT
from src.evaluation import evaluate, masked_loss_sums, summarize, write_csv
from src.metrics import translation_scores
from src.pose_model import PoseConfig, add_model_arguments, build_model


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_model_arguments(parser)
    check = parser.add_argument_group("Evaluation check")
    check.add_argument("--dataset", choices=("separate", "asl", "estsl"), default="separate")
    check.add_argument("--target-language", choices=LANGUAGES, default="en")
    check.add_argument(
        "--pose-mode",
        nargs="+",
        choices=POSE_MODES,
        default=POSE_MODES,
        help="One or more pose conditions",
    )
    check.add_argument("--check-size", type=int, default=4, help="Validation clips per dataset")
    check.add_argument("--max-new-tokens", type=int, default=12, help="Generation limit only")
    check.add_argument("--seed", type=int, default=42)
    check.add_argument("--models-dir", type=Path, default=ROOT / "models")
    check.add_argument("--data-root", type=Path, default=DATA)
    check.add_argument("--output-root", type=Path, default=ROOT / "results" / "evaluation_check")
    check.add_argument(
        "--self-test-only",
        action="store_true",
        help="Check scoring with known answers without datasets or weights",
    )
    args = parser.parse_args()
    if min(args.check_size, args.max_new_tokens) < 1:
        parser.error("--check-size and --max-new-tokens must be positive")
    if len(set(args.pose_mode)) != len(args.pose_mode):
        parser.error("Choose each pose condition only once")
    if args.target_language == "et" and args.dataset != "estsl":
        parser.error("Use --dataset estsl with --target-language et")
    if args.target_language != "en" and args.model != "mt5-base":
        parser.error("Use --model mt5-base for Estonian or native targets")
    return args


def check_scores():
    """Catch incorrect metric wiring even if a fresh projection generates nothing."""
    refs = ["The signer lifts both hands.", "Palun sulgege uks enda järel."]
    perfect = translation_scores(refs, refs)
    empty = translation_scores(["", ""], refs)
    for name in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "chrF", "chrF++"):
        if not math.isclose(perfect[name], 100.0, abs_tol=1e-6) or empty[name] != 0:
            raise RuntimeError(f"Incorrect score for {name}")

    # Three valid labels with probabilities 1/2, 1/4 and 1/4. The fourth is padding.
    logits = torch.tensor([[[1.0, 1.0], [1.0, 99.0]], [[1.0, 3.0], [3.0, 1.0]]]).log()
    totals, counts = masked_loss_sums(logits, torch.tensor([[0, -100], [0, 1]]))
    rows = [
        {"reference": ref, "prediction": ref, "tokens": n, "loss_sum": s, "target_shortened": False}
        for ref, n, s in zip(refs, counts.tolist(), totals.tolist())
    ]
    result = summarize(rows)
    if (
        counts.tolist() != [1, 2]
        or not math.isclose(result["cross_entropy"], 5 * math.log(2) / 3, abs_tol=1e-6)
        or not math.isclose(result["mean_clip_ce"], 1.5 * math.log(2), abs_tol=1e-6)
    ):
        raise RuntimeError("Incorrect padding mask or loss aggregation")
    print("PASS known translations, empty translations, masked loss and both averages")


def main():
    args = arguments()
    check_scores()
    if args.self_test_only:
        return

    config = PoseConfig.from_args(args)
    torch.manual_seed(args.seed)
    run = os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output_root / run
    output.mkdir(parents=True, exist_ok=False)
    print(f"CPU validation check only. No training. Saving to {output}")
    print("Fresh pose projection. Scores are for software verification only.")
    model, tokenizer = build_model(config, args.models_dir)
    model.eval()
    batch_size = min(args.check_size, config.batch_size)
    settings = {
        "purpose": "software check with an untrained pose projection",
        "architecture": asdict(config),
        "split": "val",
        "check_batch_size": batch_size,
        "arguments": vars(args),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "sacrebleu": sacrebleu.__version__,
    }
    (output / "config.json").write_text(
        json.dumps(settings, indent=2, default=str) + "\n", encoding="utf-8"
    )
    datasets = ("asl", "estsl") if args.dataset == "separate" else (args.dataset,)
    scores, predictions = [], []
    for name in datasets:
        first_ids = None
        for mode in args.pose_mode:
            loader = config.loader(
                tokenizer,
                dataset=name,
                split="val",
                root=args.data_root,
                shuffle=False,
                batch_size=batch_size,
                target_language=args.target_language,
                pose_mode=mode,
                seed=args.seed,
            )
            result, rows = evaluate(
                model, tokenizer, loader, limit=args.check_size, max_new_tokens=args.max_new_tokens
            )
            ids = [row["example_id"] for row in rows]
            if first_ids is not None and ids != first_ids:
                raise RuntimeError("Pose conditions used different target clips")
            first_ids = ids
            for row in rows:
                if (row["example_id"] != row["pose_id"]) != (mode == "shuffle-clips"):
                    raise RuntimeError("Incorrect pairing of reference and source clips")
            scores.append(result)
            predictions.extend(rows)
            print(f"PASS {name} {mode}  clips={len(rows)}  tokens={result['tokens']}")
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "scores.csv", scores)
    print("EVALUATION CHECK COMPLETE")


if __name__ == "__main__":
    main()
