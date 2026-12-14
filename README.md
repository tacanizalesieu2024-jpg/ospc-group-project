# Monte Carlo risk of a Madrid rental property portfolio

Operating Systems and Parallel Computing, group project.

**Question:** for a fund holding 500 Madrid rental properties financed with
floating-rate debt, what is the 5th-percentile 10-year IRR, and what is the
probability that the loan-to-value (LTV) covenant is breached at least once?

**Team:** 
Tomas Cañizales, Alvaro Franco, Iván Hermosilla, Enrique Lopez, Elena Santonja and Marina Villasante.
## Final results

All final experiments use the frozen financial model
identified by the Git tag `model-final`.

| Metric | Result |
|---|---:|
| Strong-scaling workload | 100,000 scenarios |
| Sequential Python runtime | 672.5467 s |
| Best Python process pool runtime | 39.0551 s |
| Best parallel Numba runtime (16 workers) | 10.8551 s |
| Parallel Numba overall speedup | 61.96x |
| Best Numba process pool runtime | 3.0885 s |
| Overall acceleration | 217.76x |
| Numba pool parallel speedup | 23.85x |
| Numba pool weak efficiency at 64 workers | 68.01% |
| 5th-percentile annual IRR | 14.2676% |
| Median annual IRR | 16.8661% |
| Observed LTV breaches | 0 / 100,000 |

Zero observed breaches does not establish zero underlying risk.

The complete methodology, results, profiling analysis,
Amdahl's Law comparison and experimental limitations are
available in [Final benchmark results](docs/final_results.md).

## Layout

| Path | Content |
|---|---|
| `src/model.py` | Frozen financial model |
| `src/common.py` | Shared CLI, timing and logging |
| `src/sequential.py` | Sequential Python baseline |
| `src/pool.py` | Python multiprocessing |
| `src/threads.py` | Python threading |
| `src/vectorized.py` | NumPy vectorization |
| `src/numba_version.py` | Serial Numba |
| `src/numba_parallel.py` | Parallel Numba using prange and threaded RNG |
| `src/numba_pool.py` | Numba multiprocessing |
| `src/numba_benchmark.py` | Unified Numba benchmark CLI |
| `tests/` | Numerical correctness tests |
| `jobs/final.sh` | Final benchmark execution |
| `jobs/profile_final.sh` | Final profiling execution |
| `analysis/plot_final.py` | Final tables and figures |
| `analysis/profile_numba_final.py` | Numba phase profiling |
| `results/final/` | Final measurements, logs and figures |
| `docs/final_results.md` | Final experimental analysis |
| `docs/profiling.md` | Earlier profiling investigation |

Earlier experimental results are retained for historical
reference. Final frozen-model results are stored separately
under `results/final/`.

## Run on the cluster

Open a terminal in JupyterLab
(https://jupyter.iesci.tech:8085).

From the repository root:

```bash
export PATH=/data/software/envs/ospc/bin:$PATH
export PYTHONPATH="$PWD:$PWD/src"
```

### Quick run (under 5 minutes)

After configuring the Python environment above, run
the following command from the repository root:

```bash
time python src/sequential.py --scenarios 2000 --properties 500 --seed 2026 --rep 1 --csv results/quick_run_local.csv
```

This runs 2,000 scenarios with 500 properties, one
repetition and seed 2026 using sequential Python.

No additional Slurm submission is required inside
the allocated JupyterLab session.

Verified on the fortran node on December 13, 2026:

- Wall-clock runtime: 17.232 seconds.
- Simulation runtime: 17.0967 seconds.
- 5th-percentile annual IRR: 14.3913%.
- Median annual IRR: 16.8597%.
- Observed covenant breaches: 0 out of 2,000 scenarios.

Runtime may vary depending on cluster load.

Results are appended to `results/quick_run_local.csv`.
This file is excluded from Git and does not modify
the official benchmark dataset.

This quick run is a reproducibility check, not a
replacement for the official benchmarks.

### Numerical correctness tests

```bash
python -m tests.check_equivalence
python -m tests.check_vectorized
python -m tests.check_numba
python -m tests.check_numba_parallel
python -m tests.check_numba_pool
```

Python multiprocessing and threading must match sequential
Python exactly. NumPy and Numba allow small floating-point
differences in IRR. All implementations must produce identical
scenario-level LTV breach flags in the correctness tests.

### Final measurements

Supported implementations: sequential, pool, threads,
numpy, numba_serial, numba_parallel and numba_pool.

All official measurements use 500 properties, seed 2026,
five repetitions and the haskell compute node.

Strong scaling uses 100,000 scenarios.

Example: sequential baseline.

```bash
sbatch --nodelist=haskell --dependency=singleton --cpus-per-task=64 --hint=multithread --export=ALL,VERSION=sequential,SCALING=strong,WORKERS=1,SCENARIOS=100000,REPS=5 jobs/final.sh
```

Example: Numba process pool with 32 workers.

```bash
sbatch --nodelist=haskell --dependency=singleton --cpus-per-task=64 --hint=multithread --export=ALL,VERSION=numba_pool,SCALING=strong,WORKERS=32,SCENARIOS=100000,REPS=5 jobs/final.sh
```

Parallel implementations use worker counts of
1, 2, 4, 8, 16, 32 and 64.

Sequential Python and serial Numba use one worker.
NumPy uses one worker with batch sizes 16, 64 and 128.
Parallel Numba uses batch size 64.

NumPy batch size is selected through the BATCH job variable.

### Weak scaling

Weak scaling uses 3,125 scenarios per worker for both
the Python process pool and the Numba process pool.

Example: 64-worker Numba weak-scaling measurement.

```bash
sbatch --nodelist=haskell --dependency=singleton --cpus-per-task=64 --hint=multithread --export=ALL,VERSION=numba_pool,SCALING=weak,WORKERS=64,SCENARIOS=200000,REPS=5 jobs/final.sh
```

The benchmark reserves 64 logical CPUs and selects one
hardware thread per physical core before using sibling
hardware threads.

The dotted vertical line at 32 workers in the scaling
figures marks the physical-core boundary.

Submit jobs in batches respecting Slurm submission limits.
Stop the JupyterLab server after submission to release
its two allocated CPUs.

Singleton dependencies prevent our final benchmark jobs
from overlapping, but do not exclude other users' workloads.

### Tables and figures

Regenerate the final summary tables and figures:

```bash
python analysis/plot_final.py
```

Outputs are saved in `results/final/summary/`.

The plotting script expects 165 active strong and
70 weak measurements. Superseded measurements are
preserved in `results/final/superseded/`.
Historical profiling describes parallel Numba before
the parallel random-number generation fix.

## Reproducibility

- The financial model is verified against `model-final`.
- Each scenario uses a deterministic random stream.
- Results are independent of worker count and execution
  order, subject to documented numerical tolerances.
- CSVs record repetitions, timing, node, Slurm job ID,
  node load and financial results.
- Logs record model checksum, Git revision and CPU affinity.
- Median runtime is the primary performance metric.
- Error bars represent observed minimum and maximum times.
- The diagnostic rerun is retained separately from the
  official weak-scaling dataset.

## Use of generative AI

For the final benchmarking and weak-scaling contribution,
ChatGPT assisted with implementation development, correctness
tests, Slurm scripts, benchmark planning, profiling,
diagnostic analysis, plotting and documentation.

Alvaro Franco Rodriguez executed the experiments on the
university cluster, inspected the outputs and verified
the numerical correctness and experimental results.

This disclosure covers the final benchmarking contribution.
Other team members should document their own use of
generative AI where applicable.

## Model Input Calibration

The financial model was calibrated using historical data for Madrid housing prices, rental prices, and the 12-month Euribor. Historical estimates replace illustrative values, while parameters without sufficient data remain documented assumptions.

### Calibrated parameters

| Parameter | Value | Source / Method |
|---|---:|---|
| price_drift | 0.0781 | INE IPV, CAGR (2015Q1–2026Q2) |
| price_sigma_market | 0.0326 | INE IPV, annualized quarterly volatility |
| price_sigma_idio | 0.0800 | Assumption: property-specific volatility |
| rent_drift | 0.0229 | INE IPVA Madrid, CAGR (2015–2024) |
| rent_sigma | 0.0127 | INE IPVA, standard deviation of annual growth |
| yield_low | 0.0400 | Assumed lower bound |
| yield_high | 0.0540 | Assumed upper bound |
| rate0 | 0.032386 | Banco de España, October 2026 monthly average |
| rate_mean | 0.009771 | Banco de España, 2015–October 2026 average |
| rate_sigma | 0.004949 | Monthly Euribor regression residuals, annualized |
| rate_speed | 0.3000 | Retained mean-reversion assumption |
| p_vacate | 0.020833 | Assumed average tenancy of 48 months |
| p_fill | 1.0000 | Assumed re-occupation in the next available month |

The rental yield interval has a midpoint of 4.7%, consistent with the Madrid residential gross rental yield reported by Idealista for Q4 2025.

### Data sources and periods

- INE, Housing Price Index (IPV), Comunidad de Madrid, quarterly data, 2015Q1–2026Q2, base 2025.
- INE, Experimental Rental Housing Price Index (IPVA), Madrid municipality, annual data, 2015–2024, base 2015.
- Banco de España, 12-month Euribor, series D_DNBAF172, daily observations aggregated to monthly averages, January 2015–October 2026.
- Idealista, residential gross rental yield, Madrid capital, Q4 2025.

### Methods and conversions

Housing price growth was estimated using the compound annual growth rate (CAGR). Market volatility was estimated as the standard deviation of quarterly growth multiplied by the square root of four.

Rental growth was estimated using CAGR, while rental volatility was calculated as the standard deviation of annual growth rates.

Daily Euribor observations were averaged by month and converted from percentages to decimal rates. Interest-rate volatility was estimated from monthly regression residuals and annualized using the square root of twelve.

The simulation converts annual growth rates into monthly inputs. Annual volatility coefficients are converted using the square root of twelve. Vacancy transition probabilities are already monthly.

### Assumptions and limitations

- Historical growth and volatility do not guarantee future performance.
- Regional housing price data are used as a proxy for Madrid city.
- The IPVA is an experimental annual statistic with a limited sample of years.
- The regional housing price index does not measure individual property volatility; price_sigma_idio remains an assumption.
- The rental yield bounds are assumed around the published 4.7% midpoint.
- Vacancy parameters are assumptions rather than direct estimates from observed tenant transitions.
- Euribor regression produced a negative mean-reversion estimate (-0.032). Therefore, rate_speed = 0.30 is retained as an illustrative assumption rather than an empirically calibrated value.
- The historical Euribor average is not a forecast of its future equilibrium.

### Validation

The calibrated parameters were applied to src/model.py.

The equivalence test was executed using:

    python tests/check_equivalence.py

Result: ALL CHECKS PASSED.

## Team Contributions

This project was developed collaboratively by six team members, with each member responsible for a specific aspect of the implementation, optimization, validation, or documentation.

Iván Hermosilla: Financial Model Calibration

Responsible for calibrating the financial parameters of the Monte Carlo simulation using historical data from the Spanish National Statistics Institute (INE), Banco de España, and Idealista. Developed Python scripts to estimate housing price growth, market volatility, rental growth, and Euribor parameters. Established documented assumptions for rental yields and vacancy rates, updated `src/model.py`, and explained the methodology and limitations in the README. Validated the updated financial model against the different computational implementations.

Álvaro Franco: Final Benchmarking and Performance Analysis

Responsible for executing the final computational experiments on the university cluster. Managed Slurm jobs, measured execution times across different worker configurations, and analyzed strong and weak scaling, speedup, and parallel efficiency. Contributed to profiling, reproducibility checks, final performance summaries, and experimental documentation. Also responsible for adding a quick-run example to the README to make the project easier to reproduce.

Elena Santonja: NumPy Vectorization and Reproducibility

Responsible for developing the NumPy-vectorized implementation of the Monte Carlo simulation, reducing Python interpreter overhead through numerical array operations. Tested different batch sizes and verified numerical consistency with the sequential implementation. Also assigned to perform a fresh-clone verification on the university cluster, following the README instructions and checking that the project can be executed and tested from scratch.

Marina Villasante: Numba Optimization and Final Report

Responsible for the Numba implementation, using compiled numerical operations to accelerate computationally intensive simulation tasks. Contributed to comparing optimized and original implementations while preserving financial correctness. Also responsible for consolidating the final written report, integrating each member's contribution, removing duplicated content, and ensuring consistency between the report and the final experimental results.

Tomás Cañizales: Threading Experiment and Final Presentation

Responsible for the Python threading implementation and the analysis of the Global Interpreter Lock (GIL). Examined the performance of multithreading in a CPU-bound simulation and compared its behavior with sequential and multiprocessing implementations. Also responsible for preparing the threading presentation slide, combining all team members' slides into one presentation, and coordinating the final slide deck.

Enrique Lopez: Repository Verification and Final Consistency Checks

Responsible for the final consistency review of the GitHub repository. His assigned checks include verifying contributor attribution, reviewing commit history, and ensuring that the submitted financial model matches the frozen `model-final` version. This helps protect reproducibility and ensures that the final submission uses the intended model configuration.

Team Collaboration

All team members contributed to the development and discussion of the project, including reviewing methodology, coordinating implementation decisions, preparing the final presentation, and ensuring that the simulation results remain consistent across the different execution methods.

##Use of generative AI

Generative AI tools were used as support tools during the development and documentation of this project. Claude (Anthropic) was also used for help with coding, cluster debugging, and preparing the README and presentation slides.

Their use included:
- help with explaining technical concepts and statistical calculations,
- support for debugging and improving Python scripts,
- assistance in drafting and polishing documentation text,
- help organizing task summaries and README sections.

All final decisions, code execution, calibration choices, validation checks, and submitted results were reviewed and approved by the team.  
No output produced by generative AI was accepted without verification against the project requirements, the source data, and the correctness tests included in the repository.



Claude (Anthropic) was also used for help with coding, cluster debugging, and preparing the README and presentation slides.
