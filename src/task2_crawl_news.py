"""
Task 2 — Crawl bài báo về nghệ sĩ liên quan tới ma tuý.

Hướng dẫn:
    1. Crawl tối thiểu 5 bài báo từ các trang tin tức Việt Nam.
    2. Sử dụng Crawl4AI hoặc thư viện crawling tương tự.
    3. Lưu output vào data/landing/news/
    4. Mỗi bài lưu 1 file JSON với metadata (url, title, date_crawled, content).
"""

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"


def setup_directory():
    """Tạo thư mục data/landing/news/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


ARTICLE_URLS = [
    "https://vov.vn/giai-tri/chua-day-1-thang-3-nghe-si-viet-bi-khoi-to-vi-lien-quan-ma-tuy-gay-chan-dong-post1293496.vov",
    "https://ngoisao.vnexpress.net/nhung-nghe-si-viet-nga-ngua-vi-ma-tuy-4816068.html",
    "https://vietnamnet.vn/3-nu-nghe-si-viet-tu-huy-danh-tieng-vi-lien-quan-den-ma-tuy-2514737.html",
    "https://laodong.vn/giai-tri/nhung-sao-viet-truoc-chi-dan-bi-bat-vi-lien-quan-den-ma-tuy-1421390.ldo",
    "https://afamily.vn/truoc-ntk-nguyen-cong-tri-showbiz-viet-tung-chan-dong-voi-loat-nghe-si-lien-quan-ma-tuy-20250723195932747.chn",
]


def _slug_from_url(url: str) -> str:
    """Tạo tên file từ URL."""
    path = urlparse(url).path.strip("/")
    slug = path.split("/")[-1] if path else "article"
    slug = re.sub(r"[^\w\-.]", "-", slug)
    return slug[:120] or "article"


def normalize_article_record(data: dict) -> dict:
    """Chuẩn hóa JSON bài báo về format có trường url ở top-level."""
    if "url" in data:
        return data

    metadata = data.get("metadata", {})
    return {
        "url": metadata.get("url", data.get("url", "")),
        "title": metadata.get("title", data.get("title", "Unknown")),
        "date_crawled": metadata.get(
            "crawl_time_utc",
            data.get("date_crawled", datetime.now(timezone.utc).isoformat()),
        ),
        "content_markdown": data.get(
            "content_markdown",
            data.get("content", ""),
        ),
    }


def normalize_existing_files():
    """Chuẩn hóa các file JSON đã crawl trước đó."""
    setup_directory()
    for filepath in DATA_DIR.glob("*.json"):
        data = json.loads(filepath.read_text(encoding="utf-8"))
        normalized = normalize_article_record(data)
        filepath.write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  Normalized: {filepath.name}")


async def crawl_article(url: str) -> dict:
    """
    Crawl một bài báo và trả về dict chứa metadata + content.

    Returns:
        {
            "url": str,
            "title": str,
            "date_crawled": str (ISO format),
            "content_markdown": str
        }
    """
    from crawl4ai import AsyncWebCrawler

    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=url)
        title = "Unknown"
        if result.metadata:
            title = result.metadata.get("title") or result.metadata.get("og:title") or title
        return {
            "url": url,
            "title": title,
            "date_crawled": datetime.now(timezone.utc).isoformat(),
            "content_markdown": result.markdown or "",
        }


async def crawl_all():
    """Crawl toàn bộ bài báo trong ARTICLE_URLS."""
    setup_directory()

    for i, url in enumerate(ARTICLE_URLS, 1):
        print(f"[{i}/{len(ARTICLE_URLS)}] Crawling: {url}")
        article = await crawl_article(url)

        filename = f"{_slug_from_url(url)}.json"
        filepath = DATA_DIR / filename
        filepath.write_text(
            json.dumps(article, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  Saved: {filepath}")


if __name__ == "__main__":
    setup_directory()
    normalize_existing_files()
    if not ARTICLE_URLS:
        print("Hãy điền ARTICLE_URLS trước khi chạy!")
    else:
        try:
            asyncio.run(crawl_all())
        except ModuleNotFoundError:
            print("crawl4ai chưa cài — đã chuẩn hóa file JSON hiện có.")
