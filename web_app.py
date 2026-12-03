import os
import shutil
import threading
import subprocess
import time
import re
from typing import List
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

from src.data_loader import load_local_course_docs
from src.chunking import chunk_documents
from src.retriever import DenseFaissRetriever
from src.generator import RAGGenerator
from src.build_course_dataset import create_course_materials_and_50_qa

DOCS_DIR = "data/course_docs"
if not os.path.exists(DOCS_DIR) or len(os.listdir(DOCS_DIR)) == 0:
    create_course_materials_and_50_qa(docs_dir=DOCS_DIR)

print("Initializing CourseLens RAG Engine...")
documents = load_local_course_docs(DOCS_DIR)
chunks = chunk_documents(documents, chunk_size=512, chunk_overlap=128)

retriever = DenseFaissRetriever(
    chunks=chunks,
    embed_model_name="BAAI/bge-large-en-v1.5",
    reranker_model_name="BAAI/bge-reranker-large",
    use_reranker=True
)
generator = RAGGenerator(model_name="Qwen/Qwen2.5-7B-Instruct", use_4bit=True)

app = FastAPI(title="CourseLens RAG API")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/corpus")
async def get_corpus():
    return {
        "total_chunks": len(chunks),
        "documents": [{"doc_id": d["doc_id"], "title": d["title"]} for d in documents]
    }


@app.post("/api/ask")
async def ask_question(req: QueryRequest):
    retrieved = retriever.retrieve(req.question, top_k=req.top_k)
    result = generator.generate(req.question, retrieved)
    return JSONResponse(content={
        "question": req.question,
        "answer": result["answer"],
        "sources": retrieved
    })


@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    global documents, chunks, retriever
    saved = []
    for file in files:
        dest = os.path.join(DOCS_DIR, os.path.basename(file.filename))
        with open(dest, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved.append(file.filename)

    documents = load_local_course_docs(DOCS_DIR)
    chunks = chunk_documents(documents, chunk_size=512, chunk_overlap=128)
    retriever = DenseFaissRetriever(
        chunks=chunks,
        embed_model_name="BAAI/bge-large-en-v1.5",
        reranker_model_name="BAAI/bge-reranker-large",
        use_reranker=True
    )
    return {"message": f"Indexed {len(saved)} file(s). Total chunks: {len(chunks)}"}


def start_tunnel(port: int = 8000):
    # Download cloudflared binary if not present
    if not os.path.exists("cloudflared"):
        subprocess.run(
            ["wget", "-q", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-O", "cloudflared"],
            check=True
        )
        os.chmod("cloudflared", 0o755)

    proc = subprocess.Popen(
        ["./cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )
    for line in proc.stdout:
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if match:
            print("\n" + "=" * 65)
            print(f"🚀 COURSELENS WEB DEMO IS LIVE AT: {match.group(0)}")
            print("=" * 65 + "\n")
            break


if __name__ == "__main__":
    threading.Thread(target=start_tunnel, args=(8000,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
