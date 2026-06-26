"""scripts/ingest_db.py — offline ingestion pipeline (§6.0).

Corpus thô (.txt / .pdf) trong KNOWLEDGE_DB_PATH → BGE-M3 embedding → FAISS index
+ SQLite metadata trong VECTOR_DB_PATH.

Empty folder → in "Thư mục trống, bỏ qua build DB" + sys.exit(0) — KHÔNG crash.
Per-file lỗi (FileNotFoundError, OSError) → skip file, log, tiếp tục.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Allow `python scripts/ingest_db.py` to import the src package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.knowledge_store import KnowledgeStore

logger = logging.getLogger(__name__)

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
EMBEDDING_BATCH = 16
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# (alias → canonical subject). Match SUBJECTS in src/agents/teams.py
# (toán|lý|hóa|văn|anh|others).
SUBJECT_HINTS: list[tuple[str, str]] = [
    ("toan", "toán"),
    ("toán", "toán"),
    ("math", "toán"),
    ("ly", "lý"),
    ("lý", "lý"),
    ("vatly", "lý"),
    ("vat_ly", "lý"),
    ("physics", "lý"),
    ("hoa", "hóa"),
    ("hóa", "hóa"),
    ("chemistry", "hóa"),
    ("van", "văn"),
    ("văn", "văn"),
    ("nguvan", "văn"),
    ("ngu_van", "văn"),
    ("literature", "văn"),
    ("anh", "anh"),
    ("english", "anh"),
    ("tienganh", "anh"),
    ("tieng_anh", "anh"),
]


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf_file(path: Path) -> str:
    from pdfminer.high_level import extract_text

    return extract_text(str(path))


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    step = max(1, size - overlap)
    while start < n:
        end = min(start + size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start += step
    return chunks


def infer_subject(path: Path) -> str:
    """Map filename / parent folder → canonical subject tag."""
    parts = [path.stem.lower()]
    parts.extend(p.lower() for p in path.parts[:-1])
    haystack = "".join(parts)
    for alias, canonical in SUBJECT_HINTS:
        if alias in haystack:
            return canonical
    return "others"


def block_id(source: str, idx: int) -> str:
    return f"{source}#{idx}"


def list_corpus_files(root: Path) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".pdf"}
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    knowledge_db_path = Path(os.getenv("KNOWLEDGE_DB_PATH", "data/knowledge_base"))
    vector_db_path = Path(os.getenv("VECTOR_DB_PATH", "data/vector_store"))

    files = list_corpus_files(knowledge_db_path)
    if not files:
        print("Thư mục trống, bỏ qua build DB")
        return 0

    logger.info("Found %d corpus file(s) under %s", len(files), knowledge_db_path)

    vector_db_path.mkdir(parents=True, exist_ok=True)
    index_path = vector_db_path / "index.faiss"
    db_path = vector_db_path / "knowledge.sqlite"

    store = KnowledgeStore(str(db_path))
    store.create_tables()

    all_chunks: list[dict] = []
    for file in files:
        try:
            suffix = file.suffix.lower()
            if suffix == ".txt":
                text = read_text_file(file)
            elif suffix == ".pdf":
                text = read_pdf_file(file)
            else:
                continue
        except FileNotFoundError:
            logger.warning("File không tồn tại, skip: %s", file)
            continue
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Đọc file lỗi, skip %s: %s", file, exc)
            continue

        chunks = chunk_text(text)
        if not chunks:
            logger.warning("File rỗng/không trích xuất được text, skip: %s", file)
            continue

        subject = infer_subject(file)
        source = file.relative_to(knowledge_db_path).as_posix()
        for i, c in enumerate(chunks):
            all_chunks.append(
                {
                    "id": block_id(source, i),
                    "subject": subject,
                    "source": source,
                    "content": c,
                }
            )

    if not all_chunks:
        print("Thư mục trống, bỏ qua build DB")
        return 0

    logger.info(
        "Embedding %d chunk(s) via %s (batch=%d)...",
        len(all_chunks),
        EMBEDDING_MODEL,
        EMBEDDING_BATCH,
    )
    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [c["content"] for c in all_chunks]
    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    # Memory: float16 (gzip-friendly). FAISS IndexFlatIP add needs float32.
    embeddings_f16 = embeddings.astype(np.float16)
    dim = int(embeddings_f16.shape[1])

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings_f16.astype(np.float32))

    logger.info("Saving FAISS index → %s", index_path)
    faiss.write_index(index, str(index_path))

    logger.info("Saving metadata → %s", db_path)
    for i, chunk in enumerate(all_chunks):
        store.insert_block(
            id=chunk["id"],
            subject=chunk["subject"],
            source=chunk["source"],
            content=chunk["content"],
            embedding_id=i,
        )

    n_blocks = len(all_chunks)
    if index.ntotal != n_blocks:
        logger.error(
            "Verify FAIL: index.ntotal=%d != %d (chunks)", index.ntotal, n_blocks
        )
        return 1

    print(f"Ingested {n_blocks} blocks into {vector_db_path}")
    print(f"  - FAISS index : {index_path} ({index.ntotal} vectors, dim={dim})")
    print(f"  - SQLite      : {db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
