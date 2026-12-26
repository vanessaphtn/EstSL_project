#!/usr/bin/env python3
"""Download and check the EstSL project's models. No data preparation or training.

Run from the project root with the project's .venv active.
    python scripts/download_models.py --models core
    python scripts/download_models.py --models all
    python scripts/download_models.py --models all --verify-only

Each run checks the files already present and skips matching files. A separate
staging folder keeps interrupted downloads out of the final model directories.
"""

import argparse
import hashlib
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
EXTRA = {"t5-v1_1-xl", "t5-v1_1-xxl"}
OLD_DIRECTORIES = {"t5-small": "base_t5_small", "t5-large": "base_t5_large"}

# Revisions are immutable Hugging Face Git commits. File entries contain
# the byte count and SHA-256. Only one weight format per model is needed.
# fmt: off
T5_COMMON = {
    "generation_config.json": (147, "f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a"),
    "spiece.model": (791_656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
}
T5_ORIGINAL = {
    **T5_COMMON,
    "tokenizer.json": (1_389_353, "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
}
T5_V11 = {
    **T5_COMMON,
    "special_tokens_map.json": (1_786, "4720c0fddbe4c5991334f85ad7073d9bd0a294a8ba4641a2f8dab614ca825949"),
    "tokenizer_config.json": (1_857, "b971dce1d2805c2a66da8657156e7114a30501c6ba602fc947c8bf607a3ead2d"),
}

# Each entry lists the repository, revision, embedding width, and required files.
SOURCES = {
    "t5-small": (
        "google-t5/t5-small", "df1b051c49625cf57a3d0d8d3863ed4d13564fe4", 512,
        {
            **T5_ORIGINAL,
            "config.json": (1_206, "530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1"),
            "model.safetensors": (242_043_056, "bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc"),
            "tokenizer_config.json": (2_324, "d1e7146101aa96282057f374aa9c3b260fba2109e5990edb1775d6efc70ffa3c"),
        },
    ),
    "t5-base": (
        "google-t5/t5-base", "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1", 768,
        {
            **T5_ORIGINAL,
            "config.json": (1_208, "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033"),
            "model.safetensors": (891_646_390, "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4"),
        },
    ),
    "t5-large": (
        "google-t5/t5-large", "150ebc2c4b72291e770f58e6057481c8d2ed331a", 1024,
        {
            **T5_ORIGINAL,
            "config.json": (1_209, "3ae9083d31e82430ac5ffaf87af48e4a39758c8911d33837b0d01d423fc50eeb"),
            "model.safetensors": (2_950_736_730, "bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32"),
        },
    ),
    "t5-v1_1-base": (
        "google/t5-v1_1-base", "b5fc947a416ea3cb079532cb3c2bbadeb7f800fc", 768,
        {
            **T5_V11,
            "config.json": (605, "ca0b58012f673465b94eb884d801148e44c86346380ba03cc24c268b20ecc505"),
            "pytorch_model.bin": (990_441_433, "1d51351caeff6b750968985458a25b74622657f492c01cc62dbf3a61074725eb"),
        },
    ),
    "mt5-base": (
        "google/mt5-base", "2eb15465c5dd7f72a8f7984306ad05ebc3dd1e1f", 768,
        {
            "config.json": (702, "7ce360bdccf5b665dbb8c32f6912f1d8fd394aa553c133863283a16503d6d550"),
            "generation_config.json": (147, "f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a"),
            "pytorch_model.bin": (2_329_735_129, "180573b534144580f04af026da62bf71bc976ee1b7eb311b8945e2fefde8d614"),
            "special_tokens_map.json": (65, "09059cedc26bc46bc09a52f05b92d4922e11917e87f3b92059bb1a63a59ab2c4"),
            "spiece.model": (4_309_802, "ef78f86560d809067d12bac6c09f19a462cb3af3f54d2b8acbba26e1433125d6"),
            "tokenizer_config.json": (376, "3be4bbd24c65845b1dc86186f3c7d1d61ac2e29154cb0d71133753562f8d1959"),
        },
    ),
    "unisign-how2sign": (
        "ZechengLi19/Uni-Sign", "eab251b7fe7e8521afc0e67be98add670ea40a0d", None,
        {
            "how2sign_pose_only_slt.pth": (1_186_925_007, "1bfd5f3312f04e4736f0a52f4ef9535916e6de9676a2a0d00c708748683fb00d"),
        },
    ),
    "unisign-openasl": (
        "ZechengLi19/Uni-Sign", "eab251b7fe7e8521afc0e67be98add670ea40a0d", None,
        {
            "openasl_pose_only_slt.pth": (1_186_924_838, "f836ea66bc837bbe6ed717a4b9bece87875f03ef96d4bf1092ca3dd767982798"),
        },
    ),
    "t5-v1_1-xl": (
        "google/t5-v1_1-xl", "e827710dfd12562d3ef5ea28853b2d0b31859bc6", 2048,
        {
            **T5_V11,
            "config.json": (591, "3161cffdd2de2976b67d035c32473830f9ce0058d26c7c70871dba9a994fb843"),
            "pytorch_model.bin": (11_399_285_345, "72be4ab4cb05720c91e72995ad26fb5e2785fc1648c80ad0561c45ce432447fc"),
        },
    ),
    "t5-v1_1-xxl": (
        "google/t5-v1_1-xxl", "3db67ab1af984cf10548a73467f0e5bca2aaaeb2", 4096,
        {
            **T5_V11,
            "config.json": (593, "a58c2192a7166501ad2382c3d7ca3d694a1259b71a23a1925887e5afe7adcbd8"),
            "pytorch_model.bin": (44_541_587_809, "c8407a9ae21075667be98f84f4c93e8a7bfc772a352cd2e6998f5916f7181db8"),
        },
    ),
}
# fmt: on


def matches(path, expected):
    size, digest = expected
    if not path.is_file() or path.stat().st_size != size:
        return False
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest() == digest


def download(name, filename, stage, expected):
    from huggingface_hub import hf_hub_download

    repo, revision, _, _ = SOURCES[name]
    force = False
    for attempt in range(1, 4):
        try:
            print(f"{name}  Fetching {filename}  (attempt {attempt})")
            file = Path(
                hf_hub_download(
                    repo_id=repo,
                    revision=revision,
                    filename=filename,
                    local_dir=stage,
                    force_download=force,
                )
            )
            if matches(file, expected):
                return file
            force = True
            raise ValueError(f"Checksum mismatch for staged file {file}")
        except Exception as error:
            if attempt == 3:
                raise
            print(f"{name}  Retrying {filename} after {type(error).__name__}")
            time.sleep(5 * attempt)


def prepare(name, args):
    folder = MODELS / ("unisign" if name.startswith("unisign-") else name)
    stage = MODELS / ".partial" / name
    files = SOURCES[name][3]
    print(f"{name}  Checking {folder}")
    for filename, expected in files.items():
        target = folder / filename
        if matches(target, expected):
            continue
        if target.exists() or target.is_symlink():
            raise ValueError(
                f"Unexpected file at {target}. Move it aside and rerun. It was left unchanged."
            )
        if args.verify_only:
            raise FileNotFoundError(target)

        folder.mkdir(parents=True, exist_ok=True)
        stage.mkdir(parents=True, exist_ok=True)
        candidate = None
        if args.reuse_from and name in OLD_DIRECTORIES:
            original = args.reuse_from / OLD_DIRECTORIES[name] / filename
            if matches(original, expected):
                print(f"{name}  Copying verified {original}")
                candidate = stage / filename
                shutil.copyfile(original, candidate)
                if not matches(candidate, expected):
                    raise ValueError(f"Copy failed verification for {candidate}")
        if candidate is None:
            candidate = download(name, filename, stage, expected)
        # Both directories are on the same filesystem. Only publish checked files.
        candidate.rename(target)
    print(f"{name}  Checksums verified for {len(files)} file(s)")
    return folder


def check_unisign(path):
    import torch

    # Use CPU memory mapping only after verifying the publisher's file hash.
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
    shapes = {
        "pose_proj.weight": (768, 1024),
        "mt5_model.shared.weight": (250112, 768),
        "mt5_model.lm_head.weight": (250112, 768),
    }
    for stream, size in {"body": 9, "left": 21, "right": 21, "face_all": 18}.items():
        shapes[f"proj_linear.{stream}.weight"] = (64, 3)
        shapes[f"gcn_modules.{stream}.layer0_0.gcn.A"] = (2, size, size)
    for key, shape in shapes.items():
        if key not in weights or tuple(weights[key].shape) != shape:
            raise ValueError(f"Unexpected Uni-Sign tensor {key} in {path}")
    print(f"{path.name}  Pose streams 9/21/21/18, projection and mT5 tensors verified")


def check_text(name, folder, width):
    from transformers import AutoConfig, AutoTokenizer

    # No model weights or GPU allocation needed for these local checks.
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    family = "mt5" if name == "mt5-base" else "t5"
    if (config.model_type, config.d_model) != (family, width):
        raise ValueError(f"Wrong model configuration in {folder}")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if (tok.pad_token_id, tok.eos_token_id, config.decoder_start_token_id) != (0, 1, 0):
        raise ValueError(f"Unexpected special tokens in {folder}")
    if len(tok) > config.vocab_size or tok.encode("Hello")[-1] != tok.eos_token_id:
        raise ValueError(f"Tokenizer check failed in {folder}")
    print(f"{name}  Offline configuration and tokenizer passed, width={width}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models",
        default="core",
        choices=["core", "all", *SOURCES],
        help="core = seven checkpoints. all adds T5 v1.1 XL and XXL. Or specify one name.",
    )
    parser.add_argument("--workers", type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument(
        "--reuse-from",
        type=Path,
        help="Look here for earlier base_t5_small and base_t5_large folders",
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Check local files without downloading"
    )
    args = parser.parse_args()
    names = [
        name
        for name in SOURCES
        if args.models in ("all", name) or (args.models == "core" and name not in EXTRA)
    ]
    size = sum(size for name in names for size, _ in SOURCES[name][3].values())
    print(f"Models selected = {len(names)}. Total size = {size / 1e9:.2f} GB. Folder = {MODELS}")
    if args.verify_only:
        os.environ["HF_HUB_OFFLINE"] = "1"

    # Files for each model stay together. Different models can download in parallel.
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(prepare, name, args): name for name in names}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                folder = job.result()
                _, _, width, files = SOURCES[name]
                if width is None:
                    check_unisign(folder / next(iter(files)))
                else:
                    check_text(name, folder, width)
            except Exception as error:
                print(f"FAILED {name}  {type(error).__name__}  {error}", file=sys.stderr)
                failures.append(name)
    if failures:
        raise SystemExit("Failed checks for " + ", ".join(failures))
    print(
        "MODEL VERIFICATION COMPLETE"
        if args.verify_only
        else "MODEL DOWNLOAD AND VERIFICATION COMPLETE"
    )


if __name__ == "__main__":
    main()
