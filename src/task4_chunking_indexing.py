"""
Task 4 — Chunking & Indexing vào Vector Store.

Hướng dẫn:
    1. Đọc toàn bộ markdown files từ data/standardized/
    2. Chọn 1 chunking strategy (giải thích lý do)
    3. Chọn 1 embedding model (giải thích lý do)
    4. Index vào vector store (Weaviate khuyến cáo)

Chunking options (langchain-text-splitters):
    - RecursiveCharacterTextSplitter: an toàn, phổ biến
    - MarkdownHeaderTextSplitter: tốt cho file có heading
    - SemanticChunker: dùng embedding để tách (nâng cao)

Embedding model options:
    - sentence-transformers/all-MiniLM-L6-v2 (384 dim, nhẹ)
    - BAAI/bge-m3 (1024 dim, multilingual, tốt cho tiếng Việt)
    - OpenAI text-embedding-3-small (1536 dim, API)

Vector store options:
    - Weaviate (khuyến cáo: hỗ trợ hybrid search built-in)
    - ChromaDB (đơn giản, local)
    - FAISS (chỉ dense search)

Cài đặt:
    pip install langchain-text-splitters sentence-transformers weaviate-client
"""

from pathlib import Path

STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn của bạn trong comment
# =============================================================================

# TODO: Chọn chunking strategy và giải thích vì sao
# Sử dụng RecursiveCharacterTextSplitter để phân đoạn văn bản một cách thông minh,
# ưu tiên xuống dòng, ngắt câu và từ để tránh làm mất ngữ cảnh ở giữa các đoạn.
CHUNK_SIZE = 500        # Kích thước 500 ký tự phù hợp với độ dài một đoạn văn ngắn/trung bình, đủ để giữ ngữ cảnh và không vượt quá giới hạn token của các mô hình embedding nhẹ.
CHUNK_OVERLAP = 50      # Overlap 50 ký tự (10% của chunk_size) giúp liên kết thông tin liền mạch giữa các chunks liền kề.
CHUNKING_METHOD = "recursive"  # "recursive" | "markdown_header" | "semantic"

# TODO: Chọn embedding model và giải thích
# Chọn sentence-transformers/all-MiniLM-L6-v2 vì đây là mô hình embedding cực kỳ gọn nhẹ (dung lượng nhỏ ~90MB, thời gian load và sinh embedding cực nhanh trên CPU) nhưng vẫn đem lại chất lượng biểu diễn văn bản tương đối tốt.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# TODO: Chọn vector store
# Chọn chromadb vì nó chạy local, không cần chạy docker container riêng biệt như Weaviate, khởi tạo nhanh và hỗ trợ lưu trữ vector cũng như metadata đầy đủ.
VECTOR_STORE = "chromadb"


# =============================================================================
# IMPLEMENTATION
# =============================================================================

def load_documents() -> list[dict]:
    """
    Đọc toàn bộ markdown files từ data/standardized/.

    Returns:
        List of {'content': str, 'metadata': {'source': str, 'type': str}}
    """
    documents = []
    if not STANDARDIZED_DIR.exists():
        return documents
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        doc_type = "legal" if "legal" in str(md_file.parent) else "news"
        documents.append({
            "content": content,
            "metadata": {"source": md_file.name, "type": doc_type}
        })
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk documents theo strategy đã chọn.

    Returns:
        List of {'content': str, 'metadata': dict} — mỗi item là 1 chunk
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["content"])
        for i, chunk_text in enumerate(splits):
            chunks.append({
                "content": chunk_text,
                "metadata": {**doc["metadata"], "chunk_index": i}
            })
    return chunks


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embed toàn bộ chunks bằng model đã chọn.

    Returns:
        Mỗi chunk dict được thêm key 'embedding': list[float]
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [c["content"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb.tolist()
    return chunks


def index_to_vectorstore(chunks: list[dict]):
    """
    Lưu chunks vào vector store đã chọn.
    """
    if VECTOR_STORE == "chromadb":
        import chromadb
        # Lưu vào thư mục local 'data/chromadb'
        db_path = Path(__file__).parent.parent / "data" / "chromadb"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(db_path))
        
        # Tạo hoặc lấy collection
        collection = client.get_or_create_collection(name="DrugLawDocs")
        
        # Reset collection để tránh dữ liệu trùng lặp nếu chạy lại
        try:
            client.delete_collection(name="DrugLawDocs")
            collection = client.get_or_create_collection(name="DrugLawDocs")
        except Exception:
            pass
            
        if chunks:
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            documents = [c["content"] for c in chunks]
            embeddings = [c["embedding"] for c in chunks]
            metadatas = [c["metadata"] for c in chunks]
            
            # Insert in batches
            batch_size = 4000
            for idx in range(0, len(chunks), batch_size):
                end_idx = min(idx + batch_size, len(chunks))
                collection.add(
                    ids=ids[idx:end_idx],
                    documents=documents[idx:end_idx],
                    embeddings=embeddings[idx:end_idx],
                    metadatas=metadatas[idx:end_idx]
                )
    else:
        raise NotImplementedError(f"Vector store {VECTOR_STORE} not implemented in this fast version.")


def run_pipeline():
    """Chạy toàn bộ pipeline: load → chunk → embed → index."""
    print("=" * 50)
    print("Task 4: Chunking & Indexing")
    print(f"  Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"  Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    print(f"  Vector Store: {VECTOR_STORE}")
    print("=" * 50)

    docs = load_documents()
    print(f"\n[OK] Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"[OK] Created {len(chunks)} chunks")

    chunks = embed_chunks(chunks)
    print(f"[OK] Embedded {len(chunks)} chunks")

    index_to_vectorstore(chunks)
    print("[OK] Indexed to vector store")


if __name__ == "__main__":
    run_pipeline()
