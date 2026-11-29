#!/bin/bash
#SBATCH --job-name=final_mc
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=final-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export PATH=/data/software/envs/ospc/bin:$PATH
export PYTHONPATH="$PWD:$PWD/src"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

VERSION=${VERSION:?Missing VERSION}
SCALING=${SCALING:?Missing SCALING}
WORKERS=${WORKERS:-1}
SCENARIOS=${SCENARIOS:-100000}
REPS=${REPS:-5}
BATCH=${BATCH:-64}
SEED=2026

OUT="results/final/$SCALING"
mkdir -p "$OUT"

CSV="$OUT/${VERSION}_w${WORKERS}_n${SCENARIOS}_${SLURM_JOB_ID}.csv"

# Verify the frozen financial model.
git diff --exit-code model-final -- src/model.py

echo "Git revision: $(git rev-parse HEAD)"
echo "Model checksum: $(sha256sum src/model.py)"
echo "Node: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Version: $VERSION"
echo "Scaling: $SCALING"
echo "Workers: $WORKERS"
echo "Scenarios: $SCENARIOS"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"
echo "Allowed CPUs: $(taskset -cp $$)"
echo "Load before: $(cat /proc/loadavg)"

# Select one logical CPU per physical core first,
# then use sibling hardware threads.
CPU_LIST=$(python - "$WORKERS" <<'PY'
import os
import sys
from pathlib import Path

workers = int(sys.argv[1])
groups = {}

for cpu in sorted(os.sched_getaffinity(0)):
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    socket = (root / "physical_package_id").read_text().strip()
    core = (root / "core_id").read_text().strip()
    groups.setdefault((socket, core), []).append(cpu)

if len(groups) != 32 or any(len(v) != 2 for v in groups.values()):
    raise SystemExit("Expected 32 physical cores with two threads each")

ordered = [
    cpu
    for level in range(2)
    for group in groups.values()
    for cpu in group[level:level + 1]
]

if workers > len(ordered):
    raise SystemExit("Insufficient allocated CPUs")

print(",".join(map(str, ordered[:workers])))
PY
)

echo "Selected CPUs: $CPU_LIST"

for rep in $(seq 1 "$REPS"); do

    echo "Repetition: $rep"

    COMMON=(
        --scenarios "$SCENARIOS"
        --properties 500
        --seed "$SEED"
        --rep "$rep"
        --csv "$CSV"
    )

    case "$VERSION" in

        sequential)
            taskset -c "$CPU_LIST" \
                python src/sequential.py "${COMMON[@]}"
            ;;

        pool)
            taskset -c "$CPU_LIST" \
                python src/pool.py "${COMMON[@]}" \
                --workers "$WORKERS"
            ;;

        threads)
            taskset -c "$CPU_LIST" \
                python src/threads.py "${COMMON[@]}" \
                --workers "$WORKERS"
            ;;

        numpy)
            taskset -c "$CPU_LIST" \
                /usr/bin/time -v \
                python src/vectorized.py "${COMMON[@]}" \
                --batch-size "$BATCH"
            ;;

        numba_serial)
            NUMBA_NUM_THREADS=1 \
                taskset -c "$CPU_LIST" \
                python -m src.numba_benchmark \
                "${COMMON[@]}" --mode serial --workers 1
            ;;

        numba_parallel)
            NUMBA_NUM_THREADS="$WORKERS" \
                taskset -c "$CPU_LIST" \
                python -m src.numba_benchmark \
                "${COMMON[@]}" --mode parallel \
                --workers "$WORKERS" --batch-size "$BATCH"
            ;;

        numba_pool)
            NUMBA_NUM_THREADS=1 \
                taskset -c "$CPU_LIST" \
                python -m src.numba_benchmark \
                "${COMMON[@]}" --mode pool \
                --workers "$WORKERS"
            ;;

        *)
            echo "Unknown version: $VERSION"
            exit 1
            ;;

    esac

done

echo "Load after: $(cat /proc/loadavg)"
echo "Results saved to $CSV"
