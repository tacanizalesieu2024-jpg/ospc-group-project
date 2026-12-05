"""Generate final frozen-model benchmark tables and figures."""

import csv
import statistics as st
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/final")
OUT = ROOT / "summary"
OUT.mkdir(parents=True, exist_ok=True)

WORKERS = [1, 2, 4, 8, 16, 32, 64]

LABELS = {
    "sequential": "Sequential Python",
    "pool": "Python process pool",
    "threads": "Python threads",
    "numba_serial": "Serial Numba",
    "numba_parallel": "Parallel Numba",
    "numba_pool": "Numba process pool",
    "numpy_batch_16": "NumPy (batch 16)",
    "numpy_batch_64": "NumPy (batch 64)",
    "numpy_batch_128": "NumPy (batch 128)",
}

COLORS = {
    "pool": "#2563eb",
    "threads": "#dc2626",
    "numba_parallel": "#d97706",
    "numba_pool": "#059669",
}

PARALLEL = [
    "pool", "threads", "numba_parallel", "numba_pool"
]


def read_groups(folder):
    groups = defaultdict(list)

    for path in sorted((ROOT / folder).glob("*.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (row["version"], int(row["workers"]))
                groups[key].append(row)

    return groups


def median(rows, field="elapsed_s"):
    return st.median(float(r[field]) for r in rows)


def summarize(groups, scaling):
    records = []
    baseline = median(strong[("sequential", 1)])

    for (version, workers), rows in sorted(groups.items()):
        times = [float(r["elapsed_s"]) for r in rows]
        elapsed = st.median(times)
        t1 = median(groups[(version, 1)])
        scenarios = int(rows[0]["n_scenarios"])
        ratio = t1 / elapsed

        records.append({
            "version": version,
            "workers": workers,
            "scenarios": scenarios,
            "repetitions": len(rows),
            "median_s": elapsed,
            "min_s": min(times),
            "max_s": max(times),
            "cv_pct": 100 * st.stdev(times) / st.mean(times),
            "startup_s": median(rows, "startup_s"),
            "compute_s": median(rows, "compute_s"),
            "own_time_ratio": ratio,
            "efficiency_pct": 100 * ratio / workers
                if scaling == "strong" else 100 * ratio,
            "overall_speedup": baseline / elapsed
                if scaling == "strong" else "",
            "throughput": scenarios / elapsed,
            "irr_p5": rows[0]["irr_p5"],
            "breach_count": rows[0]["breach_count"],
            "node": rows[0]["node"],
            "job_id": rows[0]["slurm_job_id"],
        })

    path = OUT / f"{scaling}_summary.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    return records


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.png")


def scaling_plot(records, versions, field, ylabel,
                 title, name, ideal=None, log_y=False):

    fig, ax = plt.subplots(figsize=(9, 5))

    for version in versions:
        rows = sorted(
            [r for r in records if r["version"] == version],
            key=lambda r: r["workers"]
        )

        x = [r["workers"] for r in rows]
        y = [r[field] for r in rows]

        ax.plot(x, y, marker="o", linewidth=2,
                color=COLORS[version],
                label=LABELS[version])

        if field == "median_s":
            low = [r["median_s"] - r["min_s"] for r in rows]
            high = [r["max_s"] - r["median_s"] for r in rows]

            ax.errorbar(
                x, y, yerr=[low, high], fmt="none",
                color=COLORS[version], capsize=3,
                alpha=0.6
            )

    if ideal == "linear":
        ax.plot(WORKERS, WORKERS, "--",
                color="gray", label="Ideal scaling")

    elif ideal == "efficiency":
        ax.axhline(100, linestyle="--",
                   color="gray", label="Ideal efficiency")

    if name == "weak_runtime":
        ax.scatter(
            [4], [diagnostic_time], marker="D",
            facecolors="none", edgecolors="#059669",
            s=100, label="Numba diagnostic rerun",
            zorder=5
        )

    if name == "weak_efficiency":
        ax.scatter(
            [4], [diagnostic_efficiency], marker="D",
            facecolors="none", edgecolors="#059669",
            s=100, label="Numba diagnostic rerun",
            zorder=5
        )

    ax.set_xscale("log", base=2)

    if log_y:
        ax.set_yscale("log")

    ax.set_xticks(WORKERS)
    ax.set_xticklabels(WORKERS)
    ax.set_xlabel("Workers")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.axvline(32, linestyle=":", color="gray", alpha=0.5, label="32 physical cores")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False)
    save(fig, name)


strong = read_groups("strong")
weak = read_groups("weak")
diagnostic = read_groups("weak_diagnostic")

assert sum(map(len, strong.values())) == 165
assert sum(map(len, weak.values())) == 70
assert all(len(rows) == 5 for rows in strong.values())
assert all(len(rows) == 5 for rows in weak.values())

strong_summary = summarize(strong, "strong")
weak_summary = summarize(weak, "weak")

diagnostic_time = median(diagnostic[("numba_pool", 4)])
diagnostic_efficiency = (
    100 * median(weak[("numba_pool", 1)]) / diagnostic_time
)

scaling_plot(
    strong_summary, PARALLEL, "median_s",
    "Median runtime (seconds)",
    "Strong scaling: 100,000 scenarios",
    "strong_runtime", log_y=True
)

scaling_plot(
    strong_summary, PARALLEL, "own_time_ratio",
    "Speedup relative to own one-worker runtime",
    "Strong scaling: parallel speedup",
    "strong_speedup", ideal="linear", log_y=True
)

scaling_plot(
    strong_summary, PARALLEL, "efficiency_pct",
    "Parallel efficiency (%)",
    "Strong scaling: parallel efficiency",
    "strong_efficiency", ideal="efficiency"
)

scaling_plot(
    strong_summary, PARALLEL, "overall_speedup",
    "Speedup relative to sequential Python",
    "Overall acceleration: 100,000 scenarios",
    "overall_speedup", log_y=True
)

WEAK = ["pool", "numba_pool"]

scaling_plot(
    weak_summary, WEAK, "median_s",
    "Median runtime (seconds)",
    "Weak scaling: 3,125 scenarios per worker",
    "weak_runtime"
)

scaling_plot(
    weak_summary, WEAK, "efficiency_pct",
    "Weak-scaling efficiency (%)",
    "Weak scaling: efficiency",
    "weak_efficiency", ideal="efficiency"
)

scaling_plot(
    weak_summary, WEAK, "throughput",
    "Scenarios per second",
    "Weak scaling: throughput",
    "weak_throughput"
)

# Best measured configuration for each implementation.

best = {}

for row in strong_summary:
    v = row["version"]

    if v not in best or row["median_s"] < best[v]["median_s"]:
        best[v] = row

ranked = sorted(best.values(), key=lambda r: r["median_s"])

fig, ax = plt.subplots(figsize=(10, 6))

names = [
    f"{LABELS[r['version']]} ({r['workers']}w)"
    for r in ranked
]

bars = ax.barh(
    names, [r["median_s"] for r in ranked],
    color=[COLORS.get(r["version"], "#64748b") for r in ranked]
)

ax.bar_label(
    bars, labels=[f"{r['median_s']:.2f}s" for r in ranked],
    padding=5
)

ax.set_xscale("log")
ax.set_xlim(1, 2500)
ax.invert_yaxis()
ax.set_xlabel("Median runtime (seconds, logarithmic scale)")
ax.set_title("Best measured configuration per implementation",
             loc="left", fontweight="bold")
save(fig, "implementation_comparison")

# Numba phase profiling and Amdahl's Law.

profiles = {}

for path in sorted((ROOT / "profiling").glob("numba_phases_*.csv")):
    with path.open() as f:
        for row in csv.DictReader(f):
            profiles.setdefault(int(row["workers"]), []).append(row)

assert set(profiles) == {1, 32}
assert all(len(rows) == 3 for rows in profiles.values())

serial_fraction = median(profiles[1], "outside_fraction")

fig, ax = plt.subplots(figsize=(9, 5))

predicted = [
    1 / (serial_fraction + (1 - serial_fraction) / w)
    for w in WORKERS
]

observed = [
    median(strong[("numba_parallel", 1)])
    / median(strong[("numba_parallel", w)])
    for w in WORKERS
]

historical = read_groups("superseded")

assert all(
    len(historical[("numba_parallel", w)]) == 5
    for w in WORKERS
)

before_fix = [
    median(historical[("numba_parallel", 1)])
    / median(historical[("numba_parallel", w)])
    for w in WORKERS
]

ax.plot(WORKERS, predicted, "--o",
        label="Amdahl prediction (before fix)", color="#64748b")
ax.plot(WORKERS, before_fix, "-o",
        label="Observed before fix", color="#d97706")
ax.plot(WORKERS, observed, "-o",
        label="Observed after fix", color="#059669")

ax.scatter(
    [32],
    [median(profiles[1], "total_s")
     / median(profiles[32], "total_s")],
    marker="D", color="#2563eb",
    label="Pre-fix profiling (10,000 scenarios)"
)

ax.set_xscale("log", base=2)
ax.set_xticks(WORKERS)
ax.set_xticklabels(WORKERS)
ax.set_xlabel("Workers")
ax.set_ylabel("Speedup")
ax.set_title("Parallel Numba: before and after RNG fix",
             loc="left", fontweight="bold")
ax.grid(True, alpha=0.2)
ax.legend(frameon=False)
save(fig, "amdahl_numba")

fig, ax = plt.subplots(figsize=(8, 4.5))

outside = [
    median(profiles[w], "outside_kernel_s")
    for w in [1, 32]
]

kernel = [
    median(profiles[w], "kernel_s")
    for w in [1, 32]
]

ax.bar(["1 worker", "32 workers"], outside,
       label="Outside kernel", color="#64748b")
ax.bar(["1 worker", "32 workers"], kernel,
       bottom=outside, label="Numerical kernel",
       color="#059669")

ax.set_ylabel("Median phase time (seconds)")
ax.set_title("Pre-fix Numba profiling: 10,000 scenarios",
             loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, -0.12), ncol=2)
save(fig, "numba_profiling")

print()
print("Strong benchmark rows: 165")
print("Weak benchmark rows: 70")
print(f"Diagnostic median: {diagnostic_time:.4f}s")
print(f"Diagnostic efficiency: {diagnostic_efficiency:.2f}%")
print(f"Pre-fix estimated serial fraction: {serial_fraction:.4%}")
print(f"Amdahl prediction at 32 workers: {predicted[5]:.4f}x")
print(f"Theoretical limit: {1/serial_fraction:.4f}x")
print(f"Post-fix strong speedup at 32: {observed[5]:.4f}x")
print(f"All tables and figures saved to {OUT}")
