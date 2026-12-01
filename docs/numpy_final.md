# NumPy final results and numerical tolerances

## Final benchmark

The final experiments used 100,000 scenarios, 500 properties,
seed 2026 and five repetitions per configuration.

| Version | Median runtime (s) | Speedup against sequential |
|---|---:|---:|
| Sequential | 672.5467 | 1.00x |
| NumPy batch 16 | 114.7556 | 5.86x |
| NumPy batch 64 | 119.1450 | 5.64x |
| NumPy batch 128 | 120.7564 | 5.57x |

Sources are the following files in results/final/strong/:
- sequential_w1_n100000_38360.csv
- numpy_w1_n100000_38765.csv
- numpy_w1_n100000_38766.csv
- numpy_w1_n100000_38767.csv

Batch 16 achieved the lowest median runtime in the final experiments.
The larger batches required larger arrays and did not improve runtime.
The earlier 10,000-scenario measurements used a different model and
experimental conditions, so their batch-size ranking is not directly
comparable with these final results.

## Why small numerical differences are acceptable

Each implementation uses the same financial model and the same random
stream for each scenario. NumPy sums arrays using a different addition
order from the Python baseline. Floating-point addition is not
associative, so this can change the last digits of the result.

Numba compilation can also produce small rounding differences through
compiled arithmetic. Numerical tolerances are therefore used when
comparing IRRs.

NumPy tests use absolute tolerance 1e-10 and relative tolerance zero.
An absolute IRR difference of 1e-10 corresponds to 1e-8 percentage points.

A comparison of 200 scenarios and 500 properties with seed 2026,
using the final model, produced:
- Maximum absolute IRR difference: 6.217e-15
- Mean absolute IRR difference: 6.217e-17
- Covenant breach flag mismatches: 0

The observed maximum difference is more than four orders of magnitude
below the NumPy tolerance.

The Numba tests use absolute tolerance 1e-12 and relative tolerance 1e-10.
Their acceptance condition is:
abs(actual - reference) <= 1e-12 + 1e-10 * abs(reference).

Tolerances apply to IRRs. Covenant breach flags must match exactly.
A breach mismatch requires investigation because it changes the
classification of a scenario, even when IRR differences are small.

The NumPy equivalence test also verifies that results remain identical
across batch sizes 1, 7 and 64, including incomplete final batches.

## Reproduce the NumPy check

From the repository root, run:

    python tests/check_vectorized.py
