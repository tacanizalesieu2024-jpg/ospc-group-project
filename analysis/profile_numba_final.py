"""Measure the serial and parallel phases of Numba simulation."""

import argparse
import csv
import os
import time
from pathlib import Path

import src.numba_parallel as parallel
from src.model import generate_portfolio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--scenarios", type=int, default=10000)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    portfolio = generate_portfolio(500, 2026)

    original_batch = parallel.simulate_batch
    kernel_time = 0.0

    def timed_batch(*batch_args):
        nonlocal kernel_time
        start = time.perf_counter()
        result = original_batch(*batch_args)
        kernel_time += time.perf_counter() - start
        return result

    parallel.simulate_batch = timed_batch

    # Warm up Numba before collecting measurements.
    parallel.simulate_range_parallel(
        portfolio, 0, 1, 2026,
        workers=args.workers, batch_size=64
    )

    out = Path("results/final/profiling")
    out.mkdir(parents=True, exist_ok=True)

    job = os.environ.get("SLURM_JOB_ID", "local")
    path = out / f"numba_phases_w{args.workers}_{job}.csv"

    fields = [
        "workers", "scenarios", "repetition",
        "total_s", "kernel_s", "outside_kernel_s",
        "outside_fraction", "node", "job_id", "cpus"
    ]

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for rep in range(1, args.reps + 1):
            kernel_time = 0.0

            start = time.perf_counter()

            results = parallel.simulate_range_parallel(
                portfolio, 0, args.scenarios, 2026,
                workers=args.workers, batch_size=64
            )

            total = time.perf_counter() - start
            outside = total - kernel_time

            assert len(results) == args.scenarios

            row = {
                "workers": args.workers,
                "scenarios": args.scenarios,
                "repetition": rep,
                "total_s": total,
                "kernel_s": kernel_time,
                "outside_kernel_s": outside,
                "outside_fraction": outside / total,
                "node": os.uname().nodename,
                "job_id": job,
                "cpus": ",".join(
                    map(str, sorted(os.sched_getaffinity(0)))
                ),
            }

            writer.writerow(row)
            f.flush()

            print(
                f"workers={args.workers} rep={rep} "
                f"total={total:.4f}s "
                f"kernel={kernel_time:.4f}s "
                f"outside={outside:.4f}s "
                f"outside_fraction={outside/total:.2%}",
                flush=True
            )

    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
