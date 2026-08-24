"""
main.py — FastAPI app.

Endpoints:
  POST /upload   -> ingest a document into the vector store
  POST /ask      -> ask the agent a question
  GET  /health   -> basic healthcheck

Run with:  uvicorn backend.main:app --reload
"""

import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from .db import init_db, SessionLocal, Document, Message
from .rag import ingest_document
from .agent import run_agent
from .guardrails import validate_input

app = FastAPI(title="DocMind API")

UPLOAD_DIR = "./data/uploads"


@app.on_event("startup")
def on_startup():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    dest_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    chunk_count = ingest_document(dest_path, file.filename)

    db = SessionLocal()
    try:
        doc = Document(filename=file.filename, chunk_count=chunk_count)
        db.add(doc)
        db.commit()
    finally:
        db.close()

    return {"filename": file.filename, "chunks_indexed": chunk_count}


class AskRequest(BaseModel):
    question: str
    session_id: str = "default"


@app.post("/ask")
def ask(req: AskRequest):
    is_valid, reason = validate_input(req.question)
    if not is_valid:
        raise HTTPException(status_code=400, detail=reason)

    result = run_agent(req.question)

    db = SessionLocal()
    try:
        db.add(Message(session_id=req.session_id, role="user", content=req.question))
        db.add(Message(session_id=req.session_id, role="assistant", content=result["answer"]))
        db.commit()
    finally:
        db.close()

    return result
