from fastapi import FastAPI, File, UploadFile, HTTPException
from .db import (
    test_connection,
    init_db,
    store_document_chunks_with_embeddings,
    search_similar_chunks,
    SessionLocal,
)
from .utils.text_processing import extract_text_from_file, chunk_text
from .embeddings import get_embedding
from pydantic import BaseModel
from .llm import generate_answer_with_ollama
from pydantic import BaseModel
from typing import Optional
import os
from sqlalchemy import text
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "RAG Assistant backend is running"}

@app.get("/db-test")
def db_test():
    try:
        result = test_connection()
        return {"db_response": result}
    except Exception as e:
        # expose the error so we can see what’s wrong
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/init-db")
def init_db_route():
    try:
        init_db()
        return {"status": "database initialized"}
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    # 1) Read file bytes
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    # 2) Extract text
    try:
        text = extract_text_from_file(file.filename, raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Text extraction failed: {e}")

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract any text")

    # 3) Chunk text
    chunks = chunk_text(text, chunk_size=1000, overlap=200)
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks produced from text")

    # 4) Generate embeddings for each chunk
    try:
        embeddings = []
        for chunk in chunks:
            emb = get_embedding(chunk)
            if not emb:
                raise HTTPException(
                    status_code=500,
                    detail="Empty embedding returned for a chunk",
                )
            embeddings.append(emb)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {e}")

    # 5) Store chunks + embeddings in DB
    try:
        store_document_chunks_with_embeddings(
            doc_id=file.filename,
            chunks=chunks,
            embeddings=embeddings,
            metadata={"filename": file.filename},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    # 6) Return useful info
    return {
        "filename": file.filename,
        "total_chars": len(text),
        "num_chunks": len(chunks),
    }
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

@app.post("/query")
def query_docs(body: QueryRequest):
    q = body.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # 1) Embed the query
    try:
        query_embedding = get_embedding(q)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to embed query: {e}")

    if not query_embedding:
        raise HTTPException(
            status_code=500,
            detail="Query embedding is empty",
        )

    # 2) Vector similarity search
    try:
        hits = search_similar_chunks(query_embedding, body.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    # 3) Return raw retrieved chunks
    return {
        "query": q,
        "top_k": body.top_k,
        "results": hits,
    }


# add this request model (if not present)
class AnswerRequest(BaseModel):
    question: str
    top_k: int = 5
    model: Optional[str] = None
    temperature: Optional[float] = 0.0

# add this endpoint
@app.post("/answer")
def answer_question(body: AnswerRequest):
    q = body.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # 1) Retrieve top-k relevant chunks
    try:
        # embed the query using same local embeddings function
        query_embedding = get_embedding(q)
        hits = search_similar_chunks(query_embedding, top_k=body.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    if not hits:
        return {"answer": "", "sources": []}

    # 2) Build a prompt for the LLM using the retrieved chunks
    # Keep prompt short and explicit about using only provided context
    context_texts = []
    for h in hits:
        # include a short citation header
        src = h.get("metadata", {}) or {}
        filename = src.get("filename", h.get("doc_id", "unknown"))
        context_texts.append(f"[{filename} - chunk {h['chunk_id']}] {h['text']}")

    context_block = "\n\n".join(context_texts)

    prompt = f"""
You are a helpful assistant. Use ONLY the context provided below to answer the question. If the answer is not present, say "I don't know".

Context:
{context_block}

Question:
{q}

Answer concisely and cite the context pieces used in square brackets, for example [filename - chunk 2].
"""

    # 3) Call Ollama
    try:
        model_to_use = body.model if body.model else None
        # if model not provided, generate_answer_with_ollama will use DEFAULT_MODEL
        answer = generate_answer_with_ollama(prompt, model=model_to_use or generate_answer_with_ollama.__defaults__[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {e}")

    # 4) Return the answer and the sources we used
    sources = [{"doc_id": h["doc_id"], "chunk_id": h["chunk_id"], "distance": h["distance"]} for h in hits]

    return {"answer": answer, "sources": sources}

@app.post("/upload-replace-debug")
async def upload_replace_debug(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    filename = os.path.basename(file.filename)
    doc_id = filename.strip().lower()

    # Extract text
    try:
        text_content = extract_text_from_file(filename, raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Text extraction failed: {e}")

    if not text_content or not text_content.strip():
        raise HTTPException(status_code=400, detail="Could not extract any text")

    # Chunk
    chunks = chunk_text(text_content, chunk_size=1000, overlap=200)
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks produced from text")

    # Get embeddings
    try:
        embeddings = [get_embedding(c) for c in chunks]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {e}")

    # Get pre_count
    try:
        with SessionLocal() as sess:
            pre_count = int(sess.execute(text("SELECT count(*) FROM documents WHERE lower(doc_id)=:doc_id"), {"doc_id": doc_id}).scalar() or 0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pre-count failed: {e}")

    # Call replace function
    try:
        summary = store_document_chunks_with_embeddings(
            doc_id=doc_id,
            chunks=chunks,
            embeddings=embeddings,
            metadata={"filename": filename},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    # Get post_count (guaranteed)
    try:
        with SessionLocal() as sess:
            post_count = int(sess.execute(text("SELECT count(*) FROM documents WHERE lower(doc_id)=:doc_id"), {"doc_id": doc_id}).scalar() or 0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Post-count failed: {e}")

    # return everything
    return {
        "filename": filename,
        "doc_id_used": doc_id,
        "pre_count": pre_count,
        "summary": summary,
        "post_count": post_count,
        "note": "Expect post_count == summary['inserted'] if replacement worked"
    }