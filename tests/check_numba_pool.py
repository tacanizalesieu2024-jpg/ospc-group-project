"""Validate Numba process pool against sequential Python."""

from types import SimpleNamespace

import numpy as np

from src.model import generate_portfolio, simulate_scenario
from src.numba_pool import run


def main():
    scenarios = 40
    seed = 2026

    portfolio = generate_portfolio(500, seed)

    expected = [
        simulate_scenario(portfolio, s, seed)
        for s in range(scenarios)
    ]

    for workers, chunksize in [(1, 0), (2, 7), (2, 1)]:

        args = SimpleNamespace(
            scenarios=scenarios,
            workers=workers,
            chunksize=chunksize,
            seed=seed
        )

        actual, startup = run(portfolio, args)

        assert len(actual) == len(expected)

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

            max_diff = max(
                max_diff, abs(ref_irr - irr)
            )

        print(
            f"PASS: workers={workers}, "
            f"chunksize={chunksize}, "
            f"max IRR difference={max_diff:.3e}"
        )

    print("ALL NUMBA POOL CHECKS PASSED")


if __name__ == "__main__":
    main()
