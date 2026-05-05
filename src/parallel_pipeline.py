"""
parallel_pipeline.py
--------------------
Three execution strategies for the document inference pipeline:

  1. Serial          — baseline, one document at a time
  2. ThreadPool      — Python threading (good for I/O-bound extraction)
  3. ProcessPool     — Python multiprocessing (bypasses the GIL for CPU-bound NLP)

The module exposes `run_pipeline(files, strategy, workers)` as the unified
entry point. All three strategies return identical result schemas so they can
be compared directly in benchmarks.
"""

import time
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Literal

from src.inference_engine import run_inference


# ---------------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------------

def _serial(files: list[str]) -> tuple[list[dict], float]:
    """Process documents one at a time. Baseline for speedup calculation."""
    t_start = time.perf_counter()
    results = [run_inference(f) for f in files]
    elapsed = time.perf_counter() - t_start
    return results, elapsed


def _thread_pool(files: list[str], workers: int) -> tuple[list[dict], float]:
    """
    ThreadPoolExecutor: multiple threads, shared memory, GIL applies.
    Best for overlapping I/O (disk reads during text extraction).
    Each file is submitted as an independent future.
    """
    t_start = time.perf_counter()
    results = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_inference, f): f for f in files}
        for future in as_completed(futures):
            results.append(future.result())

    elapsed = time.perf_counter() - t_start
    return results, elapsed


def _process_pool(files: list[str], workers: int) -> tuple[list[dict], float]:
    """
    ProcessPoolExecutor: separate OS processes, no GIL contention.
    Best for CPU-bound NLP tasks (keyword extraction, readability, sentiment).
    Each worker gets its own Python interpreter and memory space.
    """
    t_start = time.perf_counter()
    results = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_inference, f): f for f in files}
        for future in as_completed(futures):
            results.append(future.result())

    elapsed = time.perf_counter() - t_start
    return results, elapsed


def _process_chunk_hybrid(chunk: list[str]) -> list[dict]:
    """
    Module-level worker function for the hybrid strategy.
    Must be at module level (not nested) so multiprocessing can pickle it.
    Runs a small ThreadPool inside each worker process for I/O overlap.
    """
    chunk_results = []
    io_threads = min(2, len(chunk))
    with ThreadPoolExecutor(max_workers=io_threads) as tex:
        futs = {tex.submit(run_inference, f): f for f in chunk}
        for fut in as_completed(futs):
            chunk_results.append(fut.result())
    return chunk_results


def _hybrid(files: list[str], workers: int) -> tuple[list[dict], float]:
    """
    Hybrid: ProcessPool for CPU-bound inference, with internal threading
    for I/O overlap during text extraction within each process.

    Architecture:
        Main process
        ├── Worker process 0  ← handles files[0::workers]
        │     └── ThreadPool (2 threads) for concurrent extraction
        ├── Worker process 1  ← handles files[1::workers]
        │     └── ThreadPool (2 threads)
        └── ...

    This mirrors real HPC node topologies: distributed processes on nodes,
    threads within each node for shared-memory parallelism.
    """
    t_start = time.perf_counter()

    # Partition files across workers (simulate node distribution)
    chunks = [files[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]  # drop empty chunks

    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_process_chunk_hybrid, chunk) for chunk in chunks]
        for future in as_completed(futures):
            results.extend(future.result())

    elapsed = time.perf_counter() - t_start
    return results, elapsed


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

Strategy = Literal["serial", "threads", "processes", "hybrid"]


def run_pipeline(
    files: list[str],
    strategy: Strategy = "processes",
    workers: int | None = None,
) -> dict:
    """
    Run the inference pipeline over a list of document paths.

    Parameters
    ----------
    files    : list of absolute or relative paths to .pdf / .docx / .txt files
    strategy : one of 'serial', 'threads', 'processes', 'hybrid'
    workers  : number of threads/processes (defaults to cpu_count)

    Returns
    -------
    dict with keys:
        strategy   : strategy name used
        workers    : worker count
        elapsed_s  : total wall-clock time
        results    : list of per-document result dicts
        summary    : aggregate statistics
    """
    if workers is None:
        workers = multiprocessing.cpu_count()

    workers = max(1, min(workers, len(files)))

    dispatch = {
        "serial":    lambda: _serial(files),
        "threads":   lambda: _thread_pool(files, workers),
        "processes": lambda: _process_pool(files, workers),
        "hybrid":    lambda: _hybrid(files, workers),
    }

    if strategy not in dispatch:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {list(dispatch)}")

    results, elapsed = dispatch[strategy]()

    # Aggregate statistics
    ok      = [r for r in results if r.get("status") == "ok"]
    errors  = [r for r in results if r.get("status") == "error"]
    skipped = [r for r in results if r.get("status") == "skipped"]

    total_chars = sum(r.get("char_count", 0) for r in ok)
    avg_ms      = (sum(r.get("total_ms", 0) for r in ok) / len(ok)) if ok else 0

    return {
        "strategy":        strategy,
        "workers":         workers,
        "elapsed_s":       round(elapsed, 4),
        "docs_total":      len(files),
        "docs_ok":         len(ok),
        "docs_error":      len(errors),
        "docs_skipped":    len(skipped),
        "total_chars":     total_chars,
        "avg_doc_ms":      round(avg_ms, 2),
        "throughput_dps":  round(len(ok) / elapsed, 3) if elapsed > 0 else 0,
        "results":         results,
    }
