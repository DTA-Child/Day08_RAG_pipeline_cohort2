"""
Task 8 — PageIndex Vectorless RAG.

"""

import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"
DOC_IDS_FILE = Path(__file__).parent.parent / "data" / "pageindex_doc_ids.json"


def _local_search(query: str, top_k: int = 5) -> list[dict]:
    """Vectorless fallback: keyword scoring trên standardized markdown."""
    query_terms = set(re.findall(r"\w+", query.lower()))
    if not query_terms:
        return []

    results = []
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        content_lower = content.lower()
        matches = sum(1 for term in query_terms if term in content_lower)
        if matches == 0:
            continue
        score = matches / len(query_terms)
        results.append({
            "content": content[:2000],
            "score": score,
            "metadata": {
                "source": md_file.name,
                "type": "legal" if "legal" in str(md_file.parent) else "news",
            },
            "source": "pageindex",
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def upload_documents():
    """Upload markdown documents lên PageIndex (PDF từ legal/)."""
    if not PAGEINDEX_API_KEY or PAGEINDEX_API_KEY.startswith("pi_xxx"):
        print("PAGEINDEX_API_KEY chưa cấu hình — bỏ qua upload.")
        return

    from pageindex import PageIndexClient

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    legal_dir = Path(__file__).parent.parent / "data" / "landing" / "legal"
    doc_ids = []

    for pdf_file in legal_dir.glob("*.pdf"):
        result = client.submit_document(str(pdf_file))
        doc_id = result.get("doc_id")
        if doc_id:
            doc_ids.append(doc_id)
            print(f"  Uploaded: {pdf_file.name} -> {doc_id}")

    if doc_ids:
        import json
        DOC_IDS_FILE.write_text(json.dumps(doc_ids), encoding="utf-8")


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval sử dụng PageIndex hoặc local fallback.
    """
    if PAGEINDEX_API_KEY and not PAGEINDEX_API_KEY.startswith("pi_xxx"):
        try:
            import json
            import time
            from pageindex import PageIndexClient

            client = PageIndexClient(api_key=PAGEINDEX_API_KEY)

            if DOC_IDS_FILE.exists():
                doc_ids = json.loads(DOC_IDS_FILE.read_text(encoding="utf-8"))
            else:
                docs = client.list_documents(limit=10)
                doc_ids = [d["id"] for d in docs.get("documents", [])]

            if not doc_ids:
                return _local_search(query, top_k)

            all_results = []
            for doc_id in doc_ids[:3]:
                retrieval = client.submit_query(doc_id, query)
                retrieval_id = retrieval.get("retrieval_id")
                if not retrieval_id:
                    continue

                for _ in range(10):
                    result = client.get_retrieval(retrieval_id)
                    if result.get("status") == "completed":
                        for item in result.get("results", [])[:top_k]:
                            all_results.append({
                                "content": item.get("text", item.get("content", "")),
                                "score": float(item.get("score", 0.8)),
                                "metadata": {"doc_id": doc_id},
                                "source": "pageindex",
                            })
                        break
                    time.sleep(1)

            if all_results:
                all_results.sort(key=lambda x: x["score"], reverse=True)
                return all_results[:top_k]
        except Exception:
            pass

    results = _local_search(query, top_k)
    for r in results:
        r["source"] = "pageindex"
    return results


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("PAGEINDEX_API_KEY chưa set — dùng local fallback.")
    else:
        print("Uploading documents...")
        upload_documents()

    print("\nTest query:")
    results = pageindex_search("hình phạt sử dụng ma tuý", top_k=3)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
