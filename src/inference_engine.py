"""
inference_engine.py
-------------------
Core AI inference logic: text extraction, keyword analysis, summarisation,
and sentiment scoring. Each function is intentionally CPU-bound so that
multiprocessing parallelism produces measurable speedup.

Swap `_llm_summarise` with any real LLM API call (OpenAI, Gemini, Claude)
to make this production-ready.
"""

import re
import time
import math
import hashlib
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------

def extract_text_from_file(path: str) -> str:
    """Extract raw text from PDF, DOCX, or TXT file."""
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(path)
    elif suffix in (".docx", ".doc"):
        return _extract_docx(path)
    elif suffix == ".txt":
        return p.read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def _extract_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


def _extract_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


# ---------------------------------------------------------------------------
# NLP inference tasks (CPU-bound, no external API needed)
# ---------------------------------------------------------------------------

def tokenise(text: str) -> list[str]:
    """Simple whitespace + punctuation tokeniser."""
    return re.findall(r"\b[a-zA-Z][a-zA-Z\-']{2,}\b", text.lower())


def keyword_extraction(text: str, top_n: int = 15) -> list[tuple[str, int]]:
    """
    TF-based keyword extraction with a stop-word filter.
    Returns list of (word, frequency) sorted by frequency descending.
    """
    STOPWORDS = {
        "the","and","for","are","but","not","you","all","can","had","her","was",
        "one","our","out","day","get","has","him","his","how","man","new","now",
        "old","see","two","way","who","boy","did","its","let","put","say","she",
        "too","use","that","with","have","this","will","your","from","they",
        "know","want","been","good","much","some","time","very","when","come",
        "here","just","like","long","make","many","more","only","over","such",
        "take","than","them","well","were","what","about","after","also","back",
        "call","down","each","even","give","into","most","need","other","part",
        "same","should","those","through","where","which","would","could","their",
        "there","these","think","first","last","little","might","never","often",
        "place","right","still","three","under","until","while","world","years",
    }
    tokens = tokenise(text)
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 3]
    counts = Counter(filtered)
    return counts.most_common(top_n)


def sentiment_score(text: str) -> dict:
    """
    Lexicon-based sentiment scorer.
    Returns dict with positive/negative/neutral ratios and compound score.
    """
    POSITIVE = {
        "good","great","excellent","amazing","wonderful","fantastic","outstanding",
        "brilliant","superb","perfect","positive","success","successful","best",
        "benefit","efficient","effective","improve","improved","improvement",
        "achieve","achieved","achievement","innovative","innovation","advanced",
        "powerful","fast","scalable","robust","reliable","accurate","optimal",
        "significant","important","valuable","strong","increase","high","better",
    }
    NEGATIVE = {
        "bad","poor","fail","failed","failure","error","slow","weak","problem",
        "issue","difficult","difficult","inefficient","ineffective","worse",
        "worst","loss","decrease","low","limited","constraint","bottleneck",
        "overhead","latency","delay","complex","complicated","expensive","risk",
    }
    tokens = tokenise(text)
    if not tokens:
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0, "compound": 0.0}

    pos = sum(1 for t in tokens if t in POSITIVE)
    neg = sum(1 for t in tokens if t in NEGATIVE)
    neu = len(tokens) - pos - neg
    total = len(tokens)

    compound = (pos - neg) / math.sqrt(total) if total > 0 else 0.0
    compound = max(-1.0, min(1.0, compound))

    return {
        "positive": round(pos / total, 4),
        "negative": round(neg / total, 4),
        "neutral":  round(neu / total, 4),
        "compound": round(compound, 4),
    }


def extractive_summary(text: str, num_sentences: int = 5) -> str:
    """
    Extractive summarisation using TF-IDF-inspired sentence scoring.
    Selects the top N sentences by term importance.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if len(s.split()) > 5]
    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    # Build word frequency map
    all_tokens = tokenise(text)
    freq = Counter(all_tokens)
    max_freq = max(freq.values()) if freq else 1

    # Score each sentence
    def score_sentence(sentence: str) -> float:
        words = tokenise(sentence)
        if not words:
            return 0.0
        return sum(freq.get(w, 0) / max_freq for w in words) / len(words)

    scored = [(score_sentence(s), i, s) for i, s in enumerate(sentences)]
    scored.sort(reverse=True)
    top = sorted(scored[:num_sentences], key=lambda x: x[1])
    return " ".join(s for _, _, s in top)


def compute_readability(text: str) -> dict:
    """
    Flesch Reading Ease and Flesch-Kincaid Grade Level.
    These are CPU-bound calculations useful for benchmarking.
    """
    sentences = re.split(r"[.!?]+", text)
    sentences = [s for s in sentences if s.strip()]
    words = re.findall(r"\b\w+\b", text)
    syllables = sum(_count_syllables(w) for w in words)

    if not sentences or not words:
        return {"flesch_ease": 0.0, "fk_grade": 0.0, "avg_sentence_length": 0.0}

    asl = len(words) / len(sentences)        # avg sentence length
    asw = syllables / len(words)             # avg syllables per word

    flesch = 206.835 - (1.015 * asl) - (84.6 * asw)
    fk_grade = (0.39 * asl) + (11.8 * asw) - 15.59

    return {
        "flesch_ease":          round(max(0, min(100, flesch)), 2),
        "fk_grade":             round(max(0, fk_grade), 2),
        "avg_sentence_length":  round(asl, 2),
        "word_count":           len(words),
        "sentence_count":       len(sentences),
        "syllable_count":       syllables,
    }


def _count_syllables(word: str) -> int:
    """Rough syllable counter using vowel-group heuristic."""
    word = word.lower().strip(".,!?;:")
    if len(word) <= 3:
        return 1
    count = len(re.findall(r"[aeiou]+", word))
    if word.endswith("e"):
        count = max(1, count - 1)
    return max(1, count)


def fingerprint(text: str) -> str:
    """SHA-256 fingerprint of document content."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Full inference pipeline for a single document
# ---------------------------------------------------------------------------

def run_inference(file_path: str) -> dict:
    """
    Run the full AI inference pipeline on a single document.
    This is the function dispatched to worker processes/threads.

    Returns a result dict with all analysis outputs and timing metadata.
    """
    t_start = time.perf_counter()
    result = {
        "file":    file_path,
        "status":  "ok",
        "error":   None,
        "timings": {},
    }

    try:
        # 1. Text extraction
        t0 = time.perf_counter()
        text = extract_text_from_file(file_path)
        result["timings"]["extraction_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        result["char_count"] = len(text)
        result["fingerprint"] = fingerprint(text)

        if len(text.strip()) < 50:
            result["status"] = "skipped"
            result["error"] = "insufficient text content"
            return result

        # 2. Keyword extraction
        t0 = time.perf_counter()
        keywords = keyword_extraction(text)
        result["keywords"] = keywords
        result["timings"]["keywords_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 3. Sentiment analysis
        t0 = time.perf_counter()
        result["sentiment"] = sentiment_score(text)
        result["timings"]["sentiment_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 4. Extractive summary
        t0 = time.perf_counter()
        result["summary"] = extractive_summary(text, num_sentences=4)
        result["timings"]["summary_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 5. Readability metrics
        t0 = time.perf_counter()
        result["readability"] = compute_readability(text)
        result["timings"]["readability_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    except Exception as exc:
        result["status"] = "error"
        result["error"]  = str(exc)

    result["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
    return result
