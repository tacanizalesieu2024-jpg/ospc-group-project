#!/bin/bash
#SBATCH --job-name=final_mc
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=profile-final-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export PATH=/data/software/envs/ospc/bin:$PATH
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

git diff --exit-code model-final -- src/model.py

echo "Git revision: $(git rev-parse HEAD)"
echo "Model checksum: $(sha256sum src/model.py)"
echo "Node: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Load before: $(cat /proc/loadavg)"
echo "Allowed CPUs: $(taskset -cp $$)"

PHYSICAL=$(python - <<'PY'
import os
from pathlib import Path

groups = {}

for cpu in sorted(os.sched_getaffinity(0)):
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    socket = int((base / "physical_package_id").read_text())
    core = int((base / "core_id").read_text())
    groups.setdefault((socket, core), []).append(cpu)

assert len(groups) == 32
assert all(len(v) == 2 for v in groups.values())

print(",".join(str(min(v)) for v in groups.values()))
PY
)

FIRST=${PHYSICAL%%,*}

echo "Physical CPUs: $PHYSICAL"
echo "Single CPU: $FIRST"

echo "===== NUMBA PHASES: ONE WORKER ====="

NUMBA_NUM_THREADS=1 taskset -c "$FIRST" \
    python analysis/profile_numba_final.py \
    --workers 1 --scenarios 10000 --reps 3

echo "===== NUMBA PHASES: 32 WORKERS ====="

NUMBA_NUM_THREADS=32 taskset -c "$PHYSICAL" \
    python analysis/profile_numba_final.py \
    --workers 32 --scenarios 10000 --reps 3

echo "===== FROZEN MODEL PYTHON PROFILE ====="

taskset -c "$FIRST" \
    python analysis/profile_versions.py \
    --scenarios 2000 \
    --out results/final/profiling

echo "Load after: $(cat /proc/loadavg)"
