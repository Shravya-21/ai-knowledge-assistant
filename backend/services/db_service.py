import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


def get_connection():
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is not set in backend/.env")
    return psycopg.connect(DATABASE_URL)


def save_document_with_chunks(
    filename: str, page_count: int, char_count: int, chunks: list[dict]
) -> int:
    """Save document metadata and its chunks to PostgreSQL, returning document_id."""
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
                INSERT INTO document_chunks (document_id, chunk_index, char_count, content)
                VALUES (%s, %s, %s, %s);
                """,
                [
                    (document_id, c["chunk_index"], c["char_count"], c["content"])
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


def init_db() -> None:
    """Create the required tables if they do not already exist."""
    with get_connection() as conn:
        with conn.cursor() as cur:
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
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id SERIAL PRIMARY KEY,
                    document_id INT REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INT NOT NULL,
                    char_count INT NOT NULL,
                    content TEXT NOT NULL
                );
                """
            )
        conn.commit()