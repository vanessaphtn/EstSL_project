# Estonian Sign Language Translation (EstSL)

We investigate whether training on American Sign Language (ASL) improves
translation of Estonian Sign Language (EstSL). We use English as the
target language for both datasets.

## 1. Install the dependencies

After cloning the repository on the University of Tartu HPC, run these
commands once.

```bash
cd ~/EstSL_project
module load python/3.10.20
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Download the ASL dataset

Run this command in the activated environment.

```bash
python scripts/download_asl.py
```

The script downloads [How2Sign ASL Landmarks](https://huggingface.co/datasets/martinctl/how2sign-asl-landmarks)
to `data/raw/asl/` (about 12 GB). It includes MediaPipe keypoints and
English sentences. No videos are downloaded.

The script checks for 35,176 examples and 2,534 keypoint files before preprocessing.
If the download is interrupted, run the same command again.

## On subsequent logins

```bash
cd ~/EstSL_project
module load python/3.10.20
source .venv/bin/activate
```
