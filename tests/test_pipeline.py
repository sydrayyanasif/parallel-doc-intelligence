"""
tests/test_pipeline.py
----------------------
Unit and integration tests for the parallel inference pipeline.
Run with: python -m pytest tests/ -v
"""

import sys
import os
import tempfile
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference_engine import (
    tokenise,
    keyword_extraction,
    sentiment_score,
    extractive_summary,
    compute_readability,
    fingerprint,
    run_inference,
)
from src.parallel_pipeline import run_pipeline


# ---------------------------------------------------------------------------
# Sample text fixtures
# ---------------------------------------------------------------------------

SAMPLE_TEXT = """
Parallel computing exploits multiple processing units to solve computational problems faster.
The theoretical speedup achievable through parallelisation is described by Amdahl's Law.
Modern high-performance computing systems use OpenMP for shared memory and MPI for distributed memory.
GPU acceleration has become increasingly important in scientific computing with CUDA and OpenCL.
Performance engineering involves profiling code to identify bottlenecks and apply optimisations.
Distributed systems achieve fault tolerance through replication across multiple nodes.
Consensus algorithms such as Raft allow distributed nodes to agree on shared state despite failures.
"""

SHORT_TEXT = "Too short."


# ---------------------------------------------------------------------------
# Inference engine unit tests
# ---------------------------------------------------------------------------

def test_tokenise_basic():
    tokens = tokenise("Hello world, this is a test.")
    assert "hello" in tokens
    assert "world" in tokens
    assert "test" in tokens


def test_tokenise_strips_punctuation():
    tokens = tokenise("computing, performance!")
    assert "computing" in tokens
    assert "performance" in tokens


def test_keyword_extraction_returns_list():
    kws = keyword_extraction(SAMPLE_TEXT, top_n=10)
    assert isinstance(kws, list)
    assert len(kws) <= 10
    assert all(isinstance(w, str) and isinstance(c, int) for w, c in kws)


def test_keyword_extraction_sorted():
    kws = keyword_extraction(SAMPLE_TEXT, top_n=10)
    counts = [c for _, c in kws]
    assert counts == sorted(counts, reverse=True)


def test_sentiment_score_structure():
    s = sentiment_score(SAMPLE_TEXT)
    assert set(s.keys()) == {"positive", "negative", "neutral", "compound"}
    assert abs(s["positive"] + s["negative"] + s["neutral"] - 1.0) < 0.01
    assert -1.0 <= s["compound"] <= 1.0


def test_sentiment_positive_text():
    pos_text = "excellent performance great improvement successful efficient robust reliable"
    s = sentiment_score(pos_text)
    assert s["positive"] > s["negative"]
    assert s["compound"] > 0


def test_sentiment_negative_text():
    neg_text = "slow failure error problem bottleneck inefficient difficult expensive"
    s = sentiment_score(neg_text)
    assert s["negative"] > s["positive"]


def test_sentiment_empty_text():
    s = sentiment_score("")
    assert s["neutral"] == 1.0
    assert s["compound"] == 0.0


def test_extractive_summary_length():
    summary = extractive_summary(SAMPLE_TEXT, num_sentences=3)
    assert isinstance(summary, str)
    assert len(summary) > 0


def test_extractive_summary_short_text():
    summary = extractive_summary("One sentence only.", num_sentences=5)
    assert isinstance(summary, str)


def test_readability_structure():
    r = compute_readability(SAMPLE_TEXT)
    assert "flesch_ease" in r
    assert "fk_grade" in r
    assert "word_count" in r
    assert r["word_count"] > 0


def test_readability_flesch_range():
    r = compute_readability(SAMPLE_TEXT)
    assert 0 <= r["flesch_ease"] <= 100


def test_fingerprint_consistent():
    f1 = fingerprint(SAMPLE_TEXT)
    f2 = fingerprint(SAMPLE_TEXT)
    assert f1 == f2
    assert len(f1) == 16


def test_fingerprint_unique():
    f1 = fingerprint(SAMPLE_TEXT)
    f2 = fingerprint(SAMPLE_TEXT + " extra")
    assert f1 != f2


# ---------------------------------------------------------------------------
# Integration: run_inference on a temp file
# ---------------------------------------------------------------------------

def _write_temp_txt(content: str) -> str:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                      delete=False, encoding="utf-8")
    tmp.write(content)
    tmp.close()
    return tmp.name


def test_run_inference_ok():
    path = _write_temp_txt(SAMPLE_TEXT)
    try:
        result = run_inference(path)
        assert result["status"] == "ok"
        assert "keywords" in result
        assert "sentiment" in result
        assert "summary" in result
        assert "readability" in result
        assert result["total_ms"] > 0
    finally:
        os.unlink(path)


def test_run_inference_short_text():
    path = _write_temp_txt(SHORT_TEXT)
    try:
        result = run_inference(path)
        assert result["status"] == "skipped"
    finally:
        os.unlink(path)


def test_run_inference_bad_file():
    result = run_inference("/nonexistent/path/file.txt")
    assert result["status"] == "error"
    assert result["error"] is not None


def test_run_inference_unsupported_type():
    tmp = tempfile.NamedTemporaryFile(suffix=".xyz", delete=False)
    tmp.close()
    try:
        result = run_inference(tmp.name)
        assert result["status"] == "error"
    finally:
        os.unlink(tmp.name)


# ---------------------------------------------------------------------------
# Integration: pipeline strategies
# ---------------------------------------------------------------------------

def _make_doc_folder(n: int = 6) -> str:
    """Create a temp folder with n .txt documents."""
    folder = tempfile.mkdtemp()
    for i in range(n):
        p = Path(folder) / f"doc_{i:02d}.txt"
        p.write_text(SAMPLE_TEXT * (i + 1), encoding="utf-8")
    return folder


def test_pipeline_serial():
    folder = _make_doc_folder()
    files = [str(p) for p in Path(folder).glob("*.txt")]
    result = run_pipeline(files, strategy="serial")
    assert result["docs_ok"] == len(files)
    assert result["elapsed_s"] > 0


def test_pipeline_threads():
    folder = _make_doc_folder()
    files = [str(p) for p in Path(folder).glob("*.txt")]
    result = run_pipeline(files, strategy="threads", workers=2)
    assert result["docs_ok"] == len(files)


def test_pipeline_processes():
    folder = _make_doc_folder()
    files = [str(p) for p in Path(folder).glob("*.txt")]
    result = run_pipeline(files, strategy="processes", workers=2)
    assert result["docs_ok"] == len(files)


def test_pipeline_hybrid():
    folder = _make_doc_folder()
    files = [str(p) for p in Path(folder).glob("*.txt")]
    result = run_pipeline(files, strategy="hybrid", workers=2)
    assert result["docs_ok"] == len(files)


def test_pipeline_result_schema():
    folder = _make_doc_folder(n=3)
    files = [str(p) for p in Path(folder).glob("*.txt")]
    result = run_pipeline(files, strategy="serial")
    required_keys = {
        "strategy", "workers", "elapsed_s", "docs_total",
        "docs_ok", "docs_error", "throughput_dps", "results"
    }
    assert required_keys.issubset(result.keys())


def test_pipeline_invalid_strategy():
    try:
        run_pipeline(["dummy.txt"], strategy="invalid")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_all_strategies_same_doc_count():
    """All strategies should process the same number of documents successfully."""
    folder = _make_doc_folder(n=8)
    files = [str(p) for p in Path(folder).glob("*.txt")]
    counts = {}
    for strat in ["serial", "threads", "processes", "hybrid"]:
        r = run_pipeline(files, strategy=strat, workers=2)
        counts[strat] = r["docs_ok"]
    assert len(set(counts.values())) == 1, f"Inconsistent counts: {counts}"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
