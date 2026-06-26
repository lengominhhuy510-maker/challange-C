"""SQLite-based metadata store for knowledge blocks (§6.1).

Each block represents a passage with {id, subject, source, content, embedding_id}.
Content is gzip-compressed before storage; embedding_id links to FAISS vector index.
"""

import gzip
import sqlite3
from pathlib import Path
from typing import Any


class KnowledgeStore:
    """SQLite store for block metadata; gzip-compresses content blobs."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        # ensure parent directory exists
        parent = Path(db_path).parent
        if str(parent) and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def create_tables(self) -> None:
        """Create the blocks table if it does not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS blocks (
                    id TEXT PRIMARY KEY,
                    subject TEXT,
                    source TEXT,
                    content BLOB,
                    embedding_id INTEGER
                )
                """
            )
            conn.commit()

    def insert_block(
        self,
        id: str,
        subject: str,
        source: str,
        content: str,
        embedding_id: int,
    ) -> None:
        """Upsert a block; gzip-compress content before storing."""
        compressed = gzip.compress(content.encode("utf-8"))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO blocks (id, subject, source, content, embedding_id)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    subject = excluded.subject,
                    source = excluded.source,
                    content = excluded.content,
                    embedding_id = excluded.embedding_id
                """,
                (id, subject, source, compressed, embedding_id),
            )
            conn.commit()

    def get_by_embedding_ids(self, ids: list[int]) -> list[dict[str, Any]]:
        """Return metadata + decompressed content for given embedding_ids."""
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        query = (
            f"SELECT id, subject, source, content, embedding_id "
            f"FROM blocks WHERE embedding_id IN ({placeholders})"
        )
        with self._connect() as conn:
            rows = conn.execute(query, ids).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            raw = row["content"]
            try:
                decompressed = gzip.decompress(raw).decode("utf-8") if raw else ""
            except (OSError, UnicodeDecodeError):
                decompressed = ""
            results.append(
                {
                    "id": row["id"],
                    "subject": row["subject"],
                    "source": row["source"],
                    "content": decompressed,
                    "embedding_id": row["embedding_id"],
                }
            )
        return results

    def get_by_subject(self, subject: str) -> list[int]:
        """Return embedding_ids whose subject matches (used to filter FAISS)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT embedding_id FROM blocks WHERE subject = ? AND embedding_id IS NOT NULL",
                (subject,),
            ).fetchall()
        return [row["embedding_id"] for row in rows]