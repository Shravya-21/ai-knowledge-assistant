import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))


def get_connection():
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is not set in backend/.env")
    return psycopg.connect(DATABASE_URL)


def _to_pgvector(values: list[float]) -> str:
    """Format a Python float list as a pgvector literal string."""
    return "[" + ",".join(str(float(v)) for v in values) + "]"


def init_db() -> None:
    """Create pgvector extension, tables, and cosine HNSW index if needed."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    filename TEXT NOT NULL,
                    page_count INT NOT NULL,
                    char_count INT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id SERIAL PRIMARY KEY,
                    document_id INT REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INT NOT NULL,
                    char_count INT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({EMBEDDING_DIMENSIONS})
                );
                """
            )
            # If the table already existed before adding embeddings:
            cur.execute(
                f"""
                ALTER TABLE document_chunks
                ADD COLUMN IF NOT EXISTS embedding vector({EMBEDDING_DIMENSIONS});
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx
                ON document_chunks USING hnsw (embedding vector_cosine_ops);
                """
            )
        conn.commit()


def save_document_with_chunks(
    filename: str, page_count: int, char_count: int, chunks: list[dict]
) -> int:
    """Save document metadata, chunks, and optional embeddings to PostgreSQL."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (filename, page_count, char_count)
                VALUES (%s, %s, %s)
                RETURNING id;
                """,
                (filename, page_count, char_count),
            )
            document_id = cur.fetchone()[0]

            cur.executemany(
                """
                INSERT INTO document_chunks
                    (document_id, chunk_index, char_count, content, embedding)
                VALUES (%s, %s, %s, %s, %s::vector);
                """,
                [
                    (
                        document_id,
                        c["chunk_index"],
                        c["char_count"],
                        c["content"],
                        _to_pgvector(c["embedding"]) if c.get("embedding") is not None else None,
                    )
                    for c in chunks
                ],
            )
        conn.commit()
    return document_id


def get_all_chunks() -> list[dict]:
    """Fetch all stored chunks from PostgreSQL."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, chunk_index, char_count, content
                FROM document_chunks
                ORDER BY document_id, chunk_index;
                """
            )
            rows = cur.fetchall()

    return [
        {
            "document_id": row[0],
            "chunk_index": row[1],
            "char_count": row[2],
            "content": row[3],
        }
        for row in rows
    ]


def search_similar_chunks(
    query_embedding: list[float], top_k: int = 2, min_similarity: float = 0.0
) -> list[dict]:
    """Find top_k most similar chunks using pgvector cosine distance (<=>)."""
    vector_literal = _to_pgvector(query_embedding)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    document_id,
                    chunk_index,
                    char_count,
                    content,
                    1 - (embedding <=> %s::vector) AS similarity_score
                FROM document_chunks
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s;
                """,
                (vector_literal, vector_literal, top_k),
            )
            rows = cur.fetchall()

    results = []
    for row in rows:
        score = float(row[4])
        if score >= min_similarity:
            results.append(
                {
                    "document_id": row[0],
                    "chunk_index": row[1],
                    "char_count": row[2],
                    "content": row[3],
                    "similarity_score": round(score, 4),
                }
            )
    return results

def list_documents() -> list[dict]:
    """Return all uploaded documents with their chunk counts."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    d.id,
                    d.filename,
                    d.page_count,
                    d.char_count,
                    d.created_at,
                    COUNT(c.id) AS total_chunks
                FROM documents d
                LEFT JOIN document_chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC;
                """
            )
            rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "filename": row[1],
            "page_count": row[2],
            "char_count": row[3],
            "created_at": row[4].isoformat() if row[4] else None,
            "total_chunks": row[5],
        }
        for row in rows
    ]


def delete_document(document_id: int) -> bool:
    """Delete a document (and its chunks via ON DELETE CASCADE). Returns True if deleted."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE id = %s RETURNING id;",
                (document_id,),
            )
            deleted = cur.fetchone() is not None
        conn.commit()
    return deleted