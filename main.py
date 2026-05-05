"""
main.py
-------
Command-line interface for the Parallel Document Intelligence Pipeline.

Examples
--------
# Process a folder of documents using multiprocessing (default)
python main.py --docs path/to/docs

# Use threading with 4 workers
python main.py --docs path/to/docs --strategy threads --workers 4

# Use hybrid (processes + threads) and save results to JSON
python main.py --docs path/to/docs --strategy hybrid --output results/output.json

# Run the benchmark suite comparing all strategies
python main.py --benchmark

# Generate sample documents and exit
python main.py --generate --docs data/samples --n 30
"""

import argparse
import json
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.parallel_pipeline import run_pipeline
from data.generate_samples import generate_samples


def collect_files(folder: str) -> list[str]:
    files = []
    for ext in ("*.pdf", "*.docx", "*.txt"):
        files.extend(str(p) for p in Path(folder).glob(ext))
    return sorted(files)


def print_summary(result: dict) -> None:
    print(f"\n{'─'*50}")
    print(f"  Strategy  : {result['strategy']}")
    print(f"  Workers   : {result['workers']}")
    print(f"  Documents : {result['docs_total']} total  "
          f"({result['docs_ok']} ok, {result['docs_error']} errors, "
          f"{result['docs_skipped']} skipped)")
    print(f"  Elapsed   : {result['elapsed_s']:.3f}s")
    print(f"  Throughput: {result['throughput_dps']:.2f} docs/sec")
    print(f"  Avg/doc   : {result['avg_doc_ms']:.1f} ms")
    print(f"  Total chars: {result['total_chars']:,}")
    print(f"{'─'*50}\n")

    for r in result["results"]:
        if r["status"] != "ok":
            continue
        fname = Path(r["file"]).name
        kws = ", ".join(w for w, _ in r.get("keywords", [])[:5])
        sentiment = r.get("sentiment", {})
        compound = sentiment.get("compound", 0)
        mood = "positive" if compound > 0.05 else ("negative" if compound < -0.05 else "neutral")
        readability = r.get("readability", {})
        grade = readability.get("fk_grade", "—")
        print(f"  [{fname}]")
        print(f"    Keywords  : {kws}")
        print(f"    Sentiment : {mood} (compound={compound:.3f})")
        print(f"    FK Grade  : {grade}  |  Words: {readability.get('word_count', '—')}")
        print(f"    Summary   : {r.get('summary', '')[:120]}...")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Parallel Document Intelligence Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--docs",      default="data/samples",
                        help="Folder with .pdf / .docx / .txt files")
    parser.add_argument("--strategy",  default="processes",
                        choices=["serial", "threads", "processes", "hybrid"],
                        help="Parallelism strategy (default: processes)")
    parser.add_argument("--workers",   type=int, default=None,
                        help="Number of workers (default: cpu_count)")
    parser.add_argument("--output",    default=None,
                        help="Save results to JSON file")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run full benchmark suite")
    parser.add_argument("--generate",  action="store_true",
                        help="Generate sample documents and exit")
    parser.add_argument("--n",         type=int, default=20,
                        help="Number of sample docs to generate (default: 20)")
    parser.add_argument("--quiet",     action="store_true",
                        help="Suppress per-document output")
    args = parser.parse_args()

    if args.generate:
        generate_samples(args.docs, n=args.n)
        return

    if args.benchmark:
        from benchmark import main as bm_main
        sys.argv = ["benchmark.py", "--docs", args.docs]
        bm_main()
        return

    # Normal run
    files = collect_files(args.docs)
    if not files:
        print(f"[!] No documents found in '{args.docs}'. Generating samples...")
        generate_samples(args.docs, n=args.n)
        files = collect_files(args.docs)

    print(f"\n[parallel-doc-intelligence]")
    print(f"  Documents : {len(files)}")
    print(f"  Strategy  : {args.strategy}")
    print(f"  Workers   : {args.workers or os.cpu_count()}")
    print(f"  Running...")

    result = run_pipeline(files, strategy=args.strategy, workers=args.workers)

    if not args.quiet:
        print_summary(result)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
