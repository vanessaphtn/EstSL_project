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

## 2. Download the ASL dataset with Slurm

The [How2Sign ASL Landmarks dataset](https://huggingface.co/datasets/martinctl/how2sign-asl-landmarks)
provides MediaPipe keypoints and English reference sentences. The download
uses about 12 GB in `data/raw/asl/` and excludes videos.

Run these commands on the HPC. If your Slurm account differs, replace
`ealloc_ati-1-tran` with your account name.

```bash
cd ~/EstSL_project
mkdir -p results/logs
sbatch --account=ealloc_ati-1-tran slurm/download_asl.sbatch
```

Save the job ID printed by Slurm. You can now disconnect. The job
activates `.venv` and runs `scripts/download_asl.py` on a CPU node.

### Check the download

Replace `12345` with your job ID. The log appears once the job starts.

```bash
cd ~/EstSL_project
JOB_ID=12345
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,ExitCode
tail -n 20 "results/logs/asl-download-${JOB_ID}.out"
```

A successful job shows `COMPLETED` with exit code `0:0`. The log should
confirm the counts before preprocessing.

```text
Found 35,176 examples and 2,534 keypoint files.
```

If the job fails, check the log before resubmitting. The compute node
needs internet access to reach Hugging Face.

## On subsequent logins

```bash
cd ~/EstSL_project
module load python/3.10.20
source .venv/bin/activate
```
