"""Parallel Numba simulation across independent scenarios."""

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from numba import njit, prange, set_num_threads

from src.model import MONTHS, PARAMS, scenario_rng
from src.numba_version import simulate_core_numba


@njit(parallel=True)
def simulate_batch(prices, rents, opex, total_price,
                   total_loan, z_market, z_idio,
                   u_vacancy, params):

    n = z_market.shape[0]
    irrs = np.empty(n, dtype=np.float64)
    breaches = np.empty(n, dtype=np.bool_)

    for i in prange(n):
        irrs[i], breaches[i] = simulate_core_numba(
            prices, rents, opex,
            total_price, total_loan,
            z_market[i], z_idio[i],
            u_vacancy[i], params
        )

    return irrs, breaches


def prepare_portfolio(portfolio):
    p = PARAMS

    params = np.array([
        p["rate0"],
        p["rate_speed"],
        p["rate_mean"],
        p["rate_sigma"],
        p["rate_floor"],
        p["rent_drift"],
        p["rent_sigma"],
        p["price_drift"],
        p["price_sigma_market"],
        p["price_sigma_idio"],
        p["p_vacate"],
        p["p_fill"],
        p["margin"],
        p["covenant_ltv"],
        p["sale_cost"],
    ], dtype=np.float64)

    return (
        np.asarray(portfolio["price"], dtype=np.float64),
        np.asarray(portfolio["rent"], dtype=np.float64),
        np.asarray(portfolio["opex"], dtype=np.float64),
        portfolio["total_price"],
        portfolio["total_loan"],
        params,
    )


def _fill_scenario(i, scenario, seed, n, z_market, z_idio, u_vacancy):
    """Draw one scenario's random numbers from its own stream (seed, scenario)."""
    rng = scenario_rng(seed, scenario)
    z_market[i] = rng.standard_normal((MONTHS, 3))
    z_idio[i] = rng.standard_normal((MONTHS, n))
    u_vacancy[i] = rng.random((MONTHS, n))


def simulate_range_parallel(portfolio, start, stop,
                            seed, workers=1, batch_size=64):
    """Simulate scenarios start..stop-1 with `workers` threads.

    Profiling showed ~90% of the time went to drawing random numbers in
    serial Python, so prange alone could not speed up the run (Amdahl).
    Now the random numbers are also drawn by `workers` threads: NumPy
    releases the GIL while filling arrays. Each scenario still uses its
    own stream, so results are identical to the serial version.
    """
    set_num_threads(workers)

    prices, rents, opex, total_price, total_loan, params = (
        prepare_portfolio(portfolio)
    )

    results = []
    n = portfolio["n"]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for first in range(start, stop, batch_size):
            last = min(first + batch_size, stop)
            size = last - first

            z_market = np.empty((size, MONTHS, 3))
            z_idio = np.empty((size, MONTHS, n))
            u_vacancy = np.empty((size, MONTHS, n))

            # list() waits until every scenario of this batch is filled
            list(executor.map(
                lambda i: _fill_scenario(i, first + i, seed, n,
                                         z_market, z_idio, u_vacancy),
                range(size)))

            irrs, breaches = simulate_batch(
                prices, rents, opex,
                total_price, total_loan,
                z_market, z_idio, u_vacancy, params
            )

            results.extend(
                (float(irr), bool(breach))
                for irr, breach in zip(irrs, breaches)
            )

    return results
