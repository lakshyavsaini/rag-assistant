from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from .models.documents import Base, Document
from typing import List, Dict, Any

DB_URL = "postgresql+psycopg://postgres:postgres@localhost:5555/ragdb"

engine = create_engine(DB_URL, echo=True, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def test_connection():
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1"))
        return result.scalar()


def init_db():
    Base.metadata.create_all(engine)


def store_document_chunks(doc_id: str, chunks, metadata: dict | None = None):
    if metadata is None:
        metadata = {}

    with SessionLocal() as session:
        for idx, chunk in enumerate(chunks):
            doc = Document(
                doc_id=doc_id,
                chunk_id=idx,
                text=chunk,
                metadata_json=metadata,
                embedding=None,
            )
            session.add(doc)
        session.commit()

def store_document_chunks_with_embeddings(
    doc_id: str,
    chunks,
    embeddings,
    metadata: dict | None = None,
):
    """
    Replace any existing chunks for doc_id, then insert new chunks with embeddings.
    Returns a dict with counts: {"deleted": X, "inserted": Y}
    """
    if metadata is None:
        metadata = {}

    # Normalize doc_id: strip + lowercase so comparisons are consistent
    doc_id_normalized = doc_id.strip().lower()

    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")

    try:
        with SessionLocal() as session:
            # Use an explicit transaction
            with session.begin():
                # 1) Count existing rows for this doc_id (normalized)
                pre_count_res = session.execute(
                    text("SELECT count(*) FROM documents WHERE lower(doc_id) = :doc_id"),
                    {"doc_id": doc_id_normalized},
                )
                pre_count = int(pre_count_res.scalar() or 0)

                # 2) Delete existing rows for this doc_id (normalized)
                del_res = session.execute(
                    text("DELETE FROM documents WHERE lower(doc_id) = :doc_id"),
                    {"doc_id": doc_id_normalized},
                )
                # SQLAlchemy's Result.rowcount may be None for some drivers; compute post-check later

                # 3) Insert new rows
                inserted = 0
                for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                    # keep db doc_id as the original normalized filename (or you can keep original)
                    doc = Document(
                        doc_id=doc_id_normalized,
                        chunk_id=idx,
                        text=chunk,
                        metadata_json=metadata,
                        embedding=emb,
                    )
                    session.add(doc)
                    inserted += 1

            # transaction committed here
        # After commit, compute post_count to be sure
        with SessionLocal() as session2:
            post_count_res = session2.execute(
                text("SELECT count(*) FROM documents WHERE lower(doc_id) = :doc_id"),
                {"doc_id": doc_id_normalized},
            )
            post_count = int(post_count_res.scalar() or 0)

        deleted = max(0, pre_count - post_count + inserted - inserted)  # best effort for deleted count
        # Simpler: deleted = pre_count
        deleted = pre_count

        return {"doc_id": doc_id_normalized, "deleted": deleted, "inserted": inserted, "post_count": post_count}
    except SQLAlchemyError as e:
        # re-raise a clearer exception
        raise

def search_similar_chunks(
    query_embedding: List[float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Return top_k most similar chunks using pgvector <-> distance.
    """

    # Convert Python list into pgvector literal format: "[1.0,2.0,3.0]"
    vector_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

    with SessionLocal() as session:
        sql = text(
            """
            SELECT
                id,
                doc_id,
                chunk_id,
                text,
                metadata_json,
                embedding <-> CAST(:query_embedding AS vector) AS distance
            FROM documents
            ORDER BY embedding <-> CAST(:query_embedding AS vector)
            LIMIT :top_k
            """
        )

        result = session.execute(
            sql,
            {
                "query_embedding": vector_str,
                "top_k": top_k,
            },
        )

        rows = result.fetchall()

        hits: List[Dict[str, Any]] = []
        for r in rows:
            hits.append(
                {
                    "id": r.id,
                    "doc_id": r.doc_id,
                    "chunk_id": r.chunk_id,
                    "text": r.text,
                    "metadata": r.metadata_json,
                    "distance": float(r.distance),
                }
            )

        return hits