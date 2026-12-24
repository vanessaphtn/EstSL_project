"""Download How2Sign pose keypoints and English sentences for the ASL baseline."""

import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

DATASET = "martinctl/how2sign-asl-landmarks"
REVISION = "b542692e3102e7565800216c494a23c4a11551da"
ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "raw" / "asl"


def verify(folder):
    """Check that the metadata and the referenced keypoint files are present."""
    json.loads((folder / "preprocessing_config.json").read_text(encoding="utf-8"))
    metadata = pq.read_table(
        folder / "metadata.parquet", columns=["sentence", "split", "shard_file"]
    )
    files = set(metadata["shard_file"].to_pylist())
    if len(metadata) != 35176 or len(files) != 2534:
        raise ValueError(f"Unexpected dataset: {len(metadata)} examples, {len(files)} files.")

    for name in sorted(files):
        path = folder / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty file: {path}. Run the script again.")

    print(f"Found {len(metadata):,} examples and {len(files):,} keypoint files.")
    print(f"Dataset location: {folder}")


def main():
    print("Downloading How2Sign keypoints and English references...")
    snapshot_download(
        repo_id=DATASET,
        repo_type="dataset",
        revision=REVISION,
        local_dir=DESTINATION,
        allow_patterns=["metadata.parquet", "preprocessing_config.json", "shards/*.npz"],
        max_workers=4,
    )
    verify(DESTINATION)


if __name__ == "__main__":
    main()
