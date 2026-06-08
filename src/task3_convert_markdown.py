"""
Task 3 — Convert toàn bộ file trong data/landing/ thành Markdown.

Sử dụng MarkItDown của Microsoft:
    https://github.com/microsoft/markitdown
"""

import json
from pathlib import Path

from markitdown import MarkItDown

LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "standardized"


def convert_legal_docs():
    """Convert PDF/DOCX files trong data/landing/legal/ sang markdown."""
    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not legal_dir.exists():
        print("  No legal directory found, skipping.")
        return

    md = MarkItDown()

    for filepath in legal_dir.iterdir():
        if filepath.suffix.lower() in (".pdf", ".docx", ".doc"):
            print(f"Converting legal file: {filepath.stem[:40]}")
            result = md.convert(str(filepath))
            content = (result.text_content or "").strip()
            output_path = output_dir / f"{filepath.stem}.md"

            if len(content) < 200 and output_path.exists():
                existing = output_path.read_text(encoding="utf-8").strip()
                if len(existing) >= 200:
                    print("  Skipped overwrite — giữ file markdown hiện có")
                    continue

            if len(content) < 200:
                print("  Warning: PDF có thể là scan/OCR — bỏ qua file rỗng")
                if output_path.exists() and output_path.stat().st_size == 0:
                    output_path.unlink()
                continue

            output_path.write_text(content, encoding="utf-8")
            print("  Saved markdown chunk")


def convert_news_articles():
    """Convert JSON crawled articles trong data/landing/news/ sang markdown."""
    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not news_dir.exists():
        print("  No news directory found, skipping.")
        return

    for filepath in news_dir.iterdir():
        if filepath.suffix.lower() != ".json":
            continue

        print(f"Converting news file: {filepath.stem[:40]}")
        data = json.loads(filepath.read_text(encoding="utf-8"))

        metadata = data.get("metadata", {})
        title = data.get("title") or metadata.get("title", "Unknown")
        url = data.get("url") or metadata.get("url", "N/A")
        crawled = data.get("date_crawled") or metadata.get("crawl_time_utc", "N/A")
        content = data.get("content_markdown") or data.get("content", "")

        header = f"# {title}\n\n"
        header += f"**Source:** {url}\n"
        header += f"**Crawled:** {crawled}\n\n---\n\n"

        output_path = output_dir / f"{filepath.stem}.md"
        output_path.write_text(header + content, encoding="utf-8")
        print("  Saved markdown chunk")


def convert_all():
    """Convert toàn bộ files."""
    print("=" * 50)
    print("Task 3: Convert to Markdown (MarkItDown)")
    print("=" * 50)

    print("\n--- Legal Documents ---")
    convert_legal_docs()

    print("\n--- News Articles ---")
    convert_news_articles()

    print("\nDone! Output at:", OUTPUT_DIR)


if __name__ == "__main__":
    convert_all()
