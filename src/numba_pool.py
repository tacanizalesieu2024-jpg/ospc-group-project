"""Process-pool Monte Carlo with Numba-compiled simulation."""

import multiprocessing as mp
import time

from src.numba_version import simulate_scenario_numba

_portfolio = None
_seed = None


def _init_worker(portfolio, seed):
    global _portfolio, _seed

    _portfolio = portfolio
    _seed = seed


def _simulate_chunk(bounds):
    start, stop = bounds

    return [
        simulate_scenario_numba(_portfolio, s, _seed)
        for s in range(start, stop)
    ]


def run(portfolio, args):
    if args.workers < 1 or args.scenarios < 1:
        raise ValueError("Workers and scenarios must be positive")

    chunksize = args.chunksize or max(
        1, args.scenarios // (4 * args.workers)
    )

    chunks = [
        (start, min(start + chunksize, args.scenarios))
        for start in range(0, args.scenarios, chunksize)
    ]

    # Compile the numerical kernel before creating workers.
    t0 = time.perf_counter()

    simulate_scenario_numba(portfolio, 0, args.seed)

    # Linux fork inherits the compiled serial Numba kernel.
    ctx = mp.get_context("fork")

    with ctx.Pool(
        args.workers,
        initializer=_init_worker,
        initargs=(portfolio, args.seed)
    ) as pool:

        startup = time.perf_counter() - t0

        chunk_results = pool.map(
            _simulate_chunk, chunks, chunksize=1
        )

    results = [
        result
        for chunk in chunk_results
        for result in chunk
    ]

    return results, startup
