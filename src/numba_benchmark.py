"""Unified benchmark for the three Numba implementations."""

import argparse
import time

from src.common import run_and_log
from src.numba_version import simulate_scenario_numba
from src.numba_parallel import simulate_range_parallel
from src.numba_pool import run as run_pool


def run_serial(portfolio, args):
    t0 = time.perf_counter()

    simulate_scenario_numba(portfolio, 0, args.seed)

    startup = time.perf_counter() - t0

    results = [
        simulate_scenario_numba(portfolio, s, args.seed)
        for s in range(args.scenarios)
    ]

    return results, startup


def run_parallel(portfolio, args):
    t0 = time.perf_counter()

    simulate_range_parallel(
        portfolio, 0, 1, args.seed,
        workers=args.workers,
        batch_size=args.batch_size
    )

    startup = time.perf_counter() - t0

    results = simulate_range_parallel(
        portfolio, 0, args.scenarios, args.seed,
        workers=args.workers,
        batch_size=args.batch_size
    )

    return results, startup


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--mode",
        choices=["serial", "parallel", "pool"],
        required=True
    )

    parser.add_argument("--scenarios", type=int, default=200)
    parser.add_argument("--properties", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunksize", type=int, default=0)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--csv", default=None)

    args = parser.parse_args()

    if min(args.scenarios, args.properties,
           args.workers, args.batch_size) < 1:
        parser.error("Simulation settings must be positive")

    if args.chunksize < 0:
        parser.error("Chunksize cannot be negative")

    if args.mode == "serial" and args.workers != 1:
        parser.error("Serial Numba requires one worker")

    implementations = {
        "serial": ("numba_serial", run_serial),
        "parallel": ("numba_parallel", run_parallel),
        "pool": ("numba_pool", run_pool),
    }

    version, run = implementations[args.mode]

    run_and_log(version, args, run)


if __name__ == "__main__":
    main()
