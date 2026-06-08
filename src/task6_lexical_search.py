"""
Task 6 — Lexical Search Module (BM25).
"""

from pathlib import Path

from rank_bm25 import BM25Okapi

from .task4_chunking_indexing import load_documents, chunk_documents

STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"

_bm25_index = None
_corpus: list[dict] = []


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def build_bm25_index(corpus: list[dict]):
    """Xây dựng BM25 index từ corpus."""
    global _bm25_index, _corpus
    _corpus = corpus
    tokenized_corpus = [_tokenize(doc["content"]) for doc in corpus]
    _bm25_index = BM25Okapi(tokenized_corpus)
    return _bm25_index


def _ensure_index():
    global _bm25_index, _corpus
    if _bm25_index is not None:
        return

    docs = load_documents()
    if not docs:
        _corpus = []
        _bm25_index = BM25Okapi([["placeholder"]])
        return

    chunks = chunk_documents(docs)
    build_bm25_index(chunks)


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Returns:
        List of {'content': str, 'score': float, 'metadata': dict}
        Sorted by score descending.
    """
    _ensure_index()

    if not _corpus:
        return []

    tokenized_query = _tokenize(query)
    scores = _bm25_index.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:top_k]

    results = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score <= 0:
            continue
        results.append({
            "content": _corpus[idx]["content"],
            "score": score,
            "metadata": _corpus[idx].get("metadata", {}),
        })

    return results


if __name__ == "__main__":
    results = lexical_search("Điều 248 tàng trữ trái phép chất ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
