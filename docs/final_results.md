# Final Benchmark Results

## 1. Experimental methodology

All final benchmarks use the frozen financial model identified
by the Git tag `model-final`.

Model SHA-256:
e9b6eb72615f97859f42a6d9e8a696072a34f4a4e8a2e8d988959319324163ee

Experimental configuration:

- Compute node: haskell.
- Portfolio: 500 properties.
- Simulation horizon: 120 months.
- Random seed: 2026.
- Five repetitions per benchmark configuration.
- Median elapsed time used as the primary performance metric.
- Strong scaling: 100,000 scenarios.
- Weak scaling: 3,125 scenarios per worker.
- Workers: 1, 2, 4, 8, 16, 32 and 64.
- Allocation: 32 physical cores and 64 logical CPUs.
- CPU affinity selects physical cores first, then sibling
  hardware threads.
- Singleton Slurm dependencies prevent our benchmark jobs
  from overlapping with each other.
- External users' workloads are not excluded.

The final dataset contains 165 active strong-scaling
measurements and 70 weak-scaling measurements, plus
separate diagnostic and profiling experiments.

The active strong-scaling dataset incorporates the updated
parallel Numba measurements and the Python pool 16-worker
rerun from commits 8484945 and c69f16e.

Superseded measurements are retained separately and are
excluded from the current performance summaries.

## 2. Sequential baseline

The original sequential Python implementation completed
100,000 scenarios in a median of 672.5467 seconds
(11 minutes and 12.55 seconds).

All five repetitions exceeded 600 seconds, satisfying the
minimum sequential runtime requirement.

## 3. Numerical correctness

All implementations use the same portfolio, scenario-specific
random streams and financial model.

Python multiprocessing and threading are tested against
sequential Python using exact equality.

NumPy uses an absolute IRR tolerance of 1e-10 and zero
relative tolerance.

All Numba implementations use an absolute IRR tolerance
of 1e-12 and a relative tolerance of 1e-10.

LTV covenant breach flags must match exactly in the
scenario-level correctness tests.

Floating-point tolerances are necessary because vectorized
reductions and compiled arithmetic can change the order
of numerical operations.

Across the official strong-scaling measurements, the
5th-percentile IRR agrees within 1e-10 in absolute terms,
and all implementations report zero covenant breaches.

## 4. Strong scaling

Speedup relative to the original sequential implementation:

    S_overall(p) = T_sequential / T_version(p)

Parallel speedup relative to each implementation's own
one-worker runtime:

    S_parallel(p) = T_version(1) / T_version(p)

Parallel efficiency:

    E(p) = S_parallel(p) / p

Best measured configurations:

| Implementation | Workers | Runtime (s) | Overall speedup |
|---|---:|---:|---:|
| Sequential Python | 1 | 672.547 | 1.00x |
| Python threads | 1 | 664.130 | 1.01x |
| Python process pool | 32 | 39.055 | 17.22x |
| NumPy, batch 16 | 1 | 114.756 | 5.86x |
| Serial Numba | 1 | 75.231 | 8.94x |
| Parallel Numba | 16 | 10.855 | 61.96x |
| Numba process pool | 64 | 3.089 | 217.76x |

### Python threads

Python threads provide no meaningful acceleration for
this CPU-bound workload. The Global Interpreter Lock
restricts concurrent execution of Python bytecode, while
thread contention and scheduling overhead increase at
higher worker counts.

At 64 workers, runtime increases to 1559.791 seconds.

### Python multiprocessing

Independent processes avoid the GIL restriction and
distribute independent Monte Carlo scenarios.

The best measured runtime is 39.055 seconds at 32 workers,
corresponding to 17.49x parallel speedup and 54.66%
parallel efficiency.

The replacement 16-worker measurement (job 41353)
achieves a median runtime of 51.8524 seconds, a parallel
speedup of 13.17x and efficiency of 82.34%.

Its coefficient of variation is approximately 1.00%,
compared with 24.47% in the superseded measurement.

Increasing to 64 workers does not improve runtime
relative to 32 workers.
This is consistent with limited benefits from simultaneous
multithreading and shared hardware resources, although
external node load also varies between measurements.

### NumPy vectorization

NumPy reduces Python interpreter overhead through
vectorized numerical operations.

Batch sizes of 16, 64 and 128 were tested.
Batch size 16 achieves the best measured runtime.

Larger batches increase temporary array sizes and memory
requirements without improving performance in these runs.

### Serial Numba

Numba compiles numerical loops into native machine code,
reducing interpreter overhead.

Serial Numba achieves an overall speedup of 8.94x.

Compilation and startup costs are included in elapsed
benchmark measurements and recorded separately.

### Parallel Numba

The original prange implementation parallelized the
numerical kernel but generated random numbers sequentially.

Following profiling, the implementation was improved by
using ThreadPoolExecutor to generate scenario-specific
random numbers concurrently. NumPy releases the GIL during
random array generation, while prange parallelizes the
compiled numerical kernel.

The deterministic random streams remain unchanged.

The updated implementation achieves its best measured
runtime at 16 workers:

- Median runtime: 10.8551 seconds.
- Overall speedup: 61.96x.
- Parallel speedup: 7.12x.
- Parallel efficiency: 44.50%.

This is approximately 7.19x faster than the original
16-worker implementation.

Runtime increases slightly at 32 and 64 workers, indicating
diminishing returns beyond 16 workers. Synchronization,
memory traffic and scheduling overhead are possible
contributors, but their individual effects were not measured.

### Numba process pool

This implementation combines compiled numerical simulation
with process-level distribution of complete scenarios.

Each process performs complete scenarios, including
random-number generation and compiled numerical simulation.
The updated prange implementation also parallelizes random
generation, but uses separate threaded preparation and
compiled kernel phases.

At 64 workers:

- Median runtime: 3.0885 seconds.
- Overall acceleration: 217.76x.
- Parallel speedup: 23.85x.
- Parallel efficiency: 37.26%.

The overall acceleration combines algorithm implementation
optimization and parallel execution. It must not be
interpreted as pure parallel speedup.

## 5. Weak scaling

Weak scaling increases the total number of scenarios
proportionally to the number of workers.

    N(p) = 3125 * p

    E_weak(p) = T(1) / T(p)

    Throughput(p) = N(p) / T(p)

Ideal weak scaling maintains constant execution time.

| Workers | Scenarios | Python pool (s) | Numba pool (s) | Python efficiency | Numba efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 3125 | 20.603 | 3.021 | 100.00% | 100.00% |
| 2 | 6250 | 20.555 | 3.019 | 100.24% | 100.04% |
| 4 | 12500 | 20.718 | 5.206 | 99.45% | 58.02% |
| 8 | 25000 | 24.316 | 3.262 | 84.73% | 92.59% |
| 16 | 50000 | 29.253 | 3.529 | 70.43% | 85.60% |
| 32 | 100000 | 27.644 | 3.704 | 74.53% | 81.54% |
| 64 | 200000 | 56.308 | 4.442 | 36.59% | 68.01% |

At 64 workers, the Numba process pool processes approximately
45,030 scenarios per second, compared with 3,552 scenarios
per second for the original Python process pool.

Efficiencies slightly above 100% at two workers are
consistent with normal measurement variation.

### Four-worker diagnostic

The original four-worker Numba weak-scaling job (40176)
produced a median runtime of 5.2057 seconds.

A separate diagnostic rerun (40303) used the same model,
workload, worker count and selected CPUs.

The initial node load decreased from 8.88 to 0.17.

The diagnostic median was 3.1976 seconds, a runtime
reduction of approximately 38.6%.

Relative to the original one-worker baseline, diagnostic
weak-scaling efficiency was 94.46%.

This supports the hypothesis that external system conditions
contributed to the original anomaly, but does not establish
node load as its sole cause.

Both measurements are retained. The original result remains
in the official weak-scaling dataset.

## 6. Profiling and Amdahl's Law

The final profiling job (40304) uses the frozen model.

The Python profile shows that simulate_scenario accounts
for approximately 81.6% of sequential profiled self time.

For 2,000 scenarios:

- Sequential profiled runtime: 13.877 seconds.
- Single-worker pool runtime: 14.124 seconds.
- Pool management overhead: 0.0147 seconds (0.10%).
- Worker compute slowdown: 1.68%.
- Identical IRRs confirmed.

These profiled measurements should not be directly compared
with unprofiled benchmark runtimes.

### Historical parallel Numba phase profiling (before RNG fix)

Three repetitions with 10,000 scenarios were measured
after compilation warm-up.

| Phase | 1 worker | 32 workers |
|---|---:|---:|
| Total runtime (s) | 7.441 | 7.513 |
| Numerical kernel (s) | 0.712 | 0.117 |
| Outside kernel (s) | 6.726 | 7.397 |

In the original implementation, the numerical kernel
accelerates by approximately 6.08x, but the overall
runtime does not improve.

The measured one-worker outside-kernel fraction is 90.3907%.

Using this as an estimate of the serial fraction:

    f_serial = 0.903907

    S(p) = 1 / (f_serial + (1 - f_serial) / p)

At 32 workers:

    Predicted speedup = 1.1026x

    Observed pre-fix strong-scaling speedup = 1.0096x

    Observed profiling speedup = approximately 0.990x

The theoretical asymptotic limit is 1.1063x.

The difference between prediction and observation is
consistent with nonideal kernel scaling and additional
execution overhead.

The outside-kernel measurement includes random-number
generation, array allocation, preparation and result
collection. It is not a measurement of RNG time alone.

The estimated serial fraction is workload-specific and
Amdahl's Law assumes ideal scaling of the parallel portion.

These profiling measurements describe the implementation
before the parallel RNG fix. They explain the original
scaling limitation but do not estimate the serial fraction
of the updated implementation.

After the fix, the observed parallel speedup at 32 workers
increases to 6.7442x. The best observed parallel speedup
is 7.1198x at 16 workers.

The before-and-after Amdahl figure retains the historical
prediction and measurements alongside the updated results.
Exceeding the historical prediction reflects a change in
the implementation, not a violation of Amdahl's Law.

### Process-pool effective serial fraction

Amdahl's Law can be inverted to estimate an effective
serial fraction from measured parallel speedup:

    f_effective = (1 / S(p) - 1 / p) / (1 - 1 / p)

At 32 workers, using each implementation's own one-worker
baseline:

| Implementation | Parallel speedup | Effective serial fraction |
|---|---:|---:|
| Python process pool | 17.49x | 2.68% |
| Numba process pool | 14.38x | 3.95% |

The Python pool's measured single-worker management overhead
was only 0.10%, substantially below its effective serial
fraction inferred at 32 workers.

The difference is consistent with communication, scheduling,
memory contention and external interference at higher
worker counts.

The effective serial fraction represents observed scaling
limitations, not a direct measurement of the fraction of
inherently sequential source code.

The 64-worker configuration additionally uses sibling
hardware threads, so workers cannot be treated as equivalent
independent physical cores.

## 7. Financial results

For 100,000 scenarios and seed 2026:

- 5th-percentile annual IRR: approximately 14.2676%.
- Median annual IRR: approximately 16.8661%.
- Observed LTV covenant breaches: 0 out of 100,000.

Zero observed breaches does not establish zero underlying
financial risk.

Repeated benchmarks use identical random seeds and are
performance repetitions, not independent Monte Carlo
samples.

## 8. Experimental limitations

- Other users' workloads can affect the shared compute node.
- CPU placement and external node load vary between jobs.
- Some multiprocessing configurations exhibit substantial
  runtime variability.
- The 32-to-64-worker comparison introduces sibling
  hardware threads rather than additional physical cores.
- Slurm MaxRSS is unavailable for some jobs; reported zero
  values must not be interpreted as zero memory consumption.
- Profiling uses smaller workloads and introduces
  instrumentation overhead.
- The historical serial fraction is an approximation
  and does not apply directly to the updated implementation.
- Replacement jobs received 64 logical CPUs, but allocation
  records alone do not establish exact CPU affinity.
- Runtime error bars show the observed minimum and maximum
  across repetitions, not confidence intervals.

## 9. Conclusion

The Numba process pool is the fastest measured implementation
for this workload, achieving a median runtime of approximately
3.09 seconds for 100,000 scenarios.

Its advantage comes from combining native numerical
compilation with parallel execution of complete independent
scenarios.

The experiments demonstrate that accelerating only a
numerical kernel is insufficient when sequential preparation
dominates overall runtime.

The parallel RNG fix addresses the bottleneck identified
during profiling, reducing the best parallel Numba runtime
from 78.028 to 10.8551 seconds.

Nevertheless, the Numba process pool remains the fastest
measured implementation for the tested workload.

## 10. Experimental artifacts

- Active strong-scaling data: results/final/strong/
- Superseded measurements: results/final/superseded/
- Raw weak-scaling data: results/final/weak/
- Diagnostic rerun: results/final/weak_diagnostic/
- Profiling data: results/final/profiling/
- Execution logs: results/final/logs/
- Summary tables and figures: results/final/summary/

Regenerate tables and figures from the repository root:

    python analysis/plot_final.py


The dotted vertical line at 32 workers in the scaling
figures identifies the physical-core boundary.

The final profiling scripts were not yet committed when
the profiling job was executed. The recorded Git revision
identifies the committed benchmark implementation, while
the profiling scripts are preserved with the final artifacts.
