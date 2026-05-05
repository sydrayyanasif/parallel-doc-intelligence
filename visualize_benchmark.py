"""Generate benchmark visualization graphs."""

import json
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

# Load results
results_file = Path("results/benchmark_results.json")
with open(results_file) as f:
    results = json.load(f)

# Get baseline (serial, workers=1)
baseline = next(r for r in results if r["strategy"] == "serial" and r["workers"] == 1)
baseline_throughput = baseline["throughput_dps"]
baseline_elapsed = baseline["elapsed_s"]

# Group by strategy
by_strategy = defaultdict(list)
for r in results:
    by_strategy[r["strategy"]].append(r)

# Sort each strategy by worker count
for strategy in by_strategy:
    by_strategy[strategy].sort(key=lambda x: x["workers"])

# Create figure with 2x2 subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Parallel Document Intelligence — Benchmark Analysis", fontsize=16, fontweight="bold")

strategies = sorted(by_strategy.keys())
colors = {"serial": "black", "threads": "blue", "processes": "red", "hybrid": "green"}

# Plot 1: Throughput vs Workers
ax = axes[0, 0]
for strategy in strategies:
    data = by_strategy[strategy]
    workers = [r["workers"] for r in data]
    throughput = [r["throughput_dps"] for r in data]
    ax.plot(workers, throughput, marker="o", label=strategy, color=colors.get(strategy), linewidth=2)

ax.axhline(baseline_throughput, color="gray", linestyle="--", alpha=0.5, label="serial baseline")
ax.set_xlabel("Number of Workers")
ax.set_ylabel("Throughput (docs/sec)")
ax.set_title("Throughput vs Worker Count")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Speedup vs Workers
ax = axes[0, 1]
for strategy in strategies:
    data = by_strategy[strategy]
    workers = [r["workers"] for r in data]
    speedups = [r["throughput_dps"] / baseline_throughput for r in data]
    ax.plot(workers, speedups, marker="s", label=strategy, color=colors.get(strategy), linewidth=2)

ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="no speedup")
ax.set_xlabel("Number of Workers")
ax.set_ylabel("Speedup (relative to serial)")
ax.set_title("Speedup vs Worker Count")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Elapsed Time vs Workers
ax = axes[1, 0]
for strategy in strategies:
    data = by_strategy[strategy]
    workers = [r["workers"] for r in data]
    elapsed = [r["elapsed_s"] * 1000 for r in data]  # Convert to ms
    ax.plot(workers, elapsed, marker="^", label=strategy, color=colors.get(strategy), linewidth=2)

ax.set_xlabel("Number of Workers")
ax.set_ylabel("Elapsed Time (ms)")
ax.set_title("Execution Time vs Worker Count")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 4: Strategy Comparison (bar chart at default worker count)
ax = axes[1, 1]
# Get results for a representative worker count (e.g., workers=2 or closest)
target_workers = 2
representative = []
for strategy in strategies:
    data = by_strategy[strategy]
    # Find closest worker count
    closest = min(data, key=lambda x: abs(x["workers"] - target_workers))
    representative.append((strategy, closest["throughput_dps"], closest["workers"]))

strategies_bar = [x[0] for x in representative]
throughputs_bar = [x[1] for x in representative]
worker_labels = [f"{x[0]}\n(w={x[2]})" for x in representative]

bars = ax.bar(worker_labels, throughputs_bar, color=[colors.get(s) for s in strategies_bar], alpha=0.7, edgecolor="black")
ax.axhline(baseline_throughput, color="gray", linestyle="--", alpha=0.5, linewidth=2, label="serial baseline")
ax.set_ylabel("Throughput (docs/sec)")
ax.set_title(f"Strategy Comparison (near {target_workers} workers)")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f"{height:.0f}", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig("results/benchmark_graphs.png", dpi=150, bbox_inches="tight")
print("[visualize_benchmark] Saved: results/benchmark_graphs.png")
plt.show()
