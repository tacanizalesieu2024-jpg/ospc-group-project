"""Validate parallel Numba against the sequential model."""

import numpy as np

from src.model import generate_portfolio, simulate_scenario
from src.numba_parallel import simulate_range_parallel
from numba import get_num_threads


def main():
    scenarios = 40
    properties = 500
    seed = 2026

    portfolio = generate_portfolio(properties, seed)

    expected = [
        simulate_scenario(portfolio, s, seed)
        for s in range(scenarios)
    ]

    for workers, batch_size in [(1, 1), (2, 7), (2, 64)]:

        actual = simulate_range_parallel(
            portfolio, 0, scenarios, seed,
            workers=workers, batch_size=batch_size
        )

        assert len(actual) == len(expected)
        assert get_num_threads() == workers

        max_diff = 0.0

        for s, (reference, result) in enumerate(
            zip(expected, actual)
        ):
            ref_irr, ref_breach = reference
            irr, breach = result

            assert np.isfinite(ref_irr) and np.isfinite(irr), "Non-finite IRR"

            assert np.isclose(
                irr, ref_irr, rtol=1e-10, atol=1e-12
            ), f"IRR mismatch: scenario {s}"

            assert ref_breach == breach, (
                f"LTV mismatch: scenario {s}"
            )

            max_diff = max(max_diff, abs(ref_irr - irr))

        print(
            f"PASS: workers={workers}, "
            f"batch_size={batch_size}, "
            f"max IRR difference={max_diff:.3e}"
        )

    print("ALL PARALLEL NUMBA CHECKS PASSED")


if __name__ == "__main__":
    main()
