"""
benchmark.py
------------
Benchmarks all four execution strategies across varying worker counts
and document batch sizes. Produces:

  - Console table (always)
  - JSON results file  → results/benchmark_results.json
  - CSV summary        → results/benchmark_summary.csv

Usage:
    python benchmark.py                        # auto-generate sample docs
    python benchmark.py --docs path/to/folder  # use your own documents
    python benchmark.py --runs 3               # average over N runs
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

# Ensure src/ is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.parallel_pipeline import run_pipeline
from data.generate_samples import generate_samples


# ---------------------------------------------------------------------------
# Pretty console table
# ---------------------------------------------------------------------------

def _table_row(strategy, workers, elapsed, throughput, speedup, docs):
    return (
        f"  {strategy:<12} {workers:>7}  {elapsed:>9.3f}s  "
        f"{throughput:>9.2f}  {speedup:>8.2f}x  {docs:>5}"
    )


def print_results_table(records: list[dict]) -> None:
    header = (
        f"  {'Strategy':<12} {'Workers':>7}  {'Elapsed':>10}  "
        f"{'Docs/sec':>9}  {'Speedup':>9}  {'Docs':>5}"
    )
    sep = "  " + "-" * (len(header) - 2)
    print("\n" + header)
    print(sep)

    baseline = None
    for r in records:
        if r["strategy"] == "serial":
            baseline = r["elapsed_s"]
        speedup = (baseline / r["elapsed_s"]) if baseline and r["elapsed_s"] > 0 else 1.0
        print(_table_row(
            r["strategy"],
            r["workers"],
            r["elapsed_s"],
            r["throughput_dps"],
            speedup,
            r["docs_ok"],
        ))
    print()


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(doc_folder: str, n_runs: int = 1) -> list[dict]:
    files = []
    for ext in ("*.pdf", "*.docx", "*.txt"):
        files.extend(str(p) for p in Path(doc_folder).glob(ext))

    if not files:
        print(f"[!] No documents found in '{doc_folder}'. Generating samples...")
        generate_samples(doc_folder, n=20)
        for ext in ("*.pdf", "*.docx", "*.txt"):
            files.extend(str(p) for p in Path(doc_folder).glob(ext))

    print(f"\n[benchmark] {len(files)} documents found in '{doc_folder}'")
    print(f"[benchmark] {n_runs} run(s) per strategy\n")

    cpu_count = os.cpu_count() or 4
    worker_options = sorted({1, 2, min(4, cpu_count), cpu_count})

    strategies = ["serial", "threads", "processes", "hybrid"]

    all_records = []

    for strategy in strategies:
        w_list = [1] if strategy == "serial" else worker_options
        for workers in w_list:
            elapsed_runs = []
            throughput_runs = []
            last_result = None

            for run_i in range(n_runs):
                result = run_pipeline(files, strategy=strategy, workers=workers)
                elapsed_runs.append(result["elapsed_s"])
                throughput_runs.append(result["throughput_dps"])
                last_result = result

            avg_elapsed    = sum(elapsed_runs) / n_runs
            avg_throughput = sum(throughput_runs) / n_runs

            record = {
                **last_result,
                "elapsed_s":       round(avg_elapsed, 4),
                "throughput_dps":  round(avg_throughput, 3),
                "n_runs":          n_runs,
            }
            record.pop("results", None)  # don't bloat the summary
            all_records.append(record)

            label = f"{strategy:<10} workers={workers}"
            print(f"  {label}  →  {avg_elapsed:.3f}s  "
                  f"({avg_throughput:.2f} docs/s)  "
                  f"[ok={last_result['docs_ok']} err={last_result['docs_error']}]")

    return all_records


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_json(records: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"[saved] {path}")


def save_csv(records: list[dict], path: str) -> None:
    if not records:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "strategy", "workers", "elapsed_s", "throughput_dps",
        "docs_total", "docs_ok", "docs_error", "avg_doc_ms", "n_runs"
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"[saved] {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Parallel inference benchmark")
    parser.add_argument("--docs", default="data/samples",
                        help="Folder containing .pdf / .docx / .txt files")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of benchmark runs to average")
    args = parser.parse_args()

    print("=" * 60)
    print("  Parallel Document Intelligence — Benchmark")
    print("=" * 60)

    records = run_benchmark(args.docs, n_runs=args.runs)

    print_results_table(records)

    save_json(records, "results/benchmark_results.json")
    save_csv(records,  "results/benchmark_summary.csv")

    # Print speedup summary
    serial = next((r for r in records if r["strategy"] == "serial"), None)
    if serial:
        print("Speedup over serial baseline:")
        for r in records:
            if r["strategy"] != "serial":
                speedup = serial["elapsed_s"] / r["elapsed_s"] if r["elapsed_s"] > 0 else 1
                print(f"  {r['strategy']:<10} workers={r['workers']}  →  {speedup:.2f}x")
        print()


if __name__ == "__main__":
    main()
