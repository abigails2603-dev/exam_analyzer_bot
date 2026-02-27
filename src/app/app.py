import json
from uuid import uuid4
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.pdf_loader import extract_text_from_pdf
from app.vectorstore import ChromaVectorStore
from app.analyzer import analyze_text
from app.predictor import generate_questions_from_topics

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PAPER_REGISTRY_PATH = DATA_DIR / "registry.json"

if PAPER_REGISTRY_PATH.exists():
    PAPER_REGISTRY = json.load(open(PAPER_REGISTRY_PATH, "r", encoding="utf-8"))
else:
    PAPER_REGISTRY = {}

def save_registry():
    json.dump(PAPER_REGISTRY, open(PAPER_REGISTRY_PATH, "w", encoding="utf-8"), indent=2)

def create_app():
    app = FastAPI(title="Exam Analyzer RAG API")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"]
    )

    vectorstore = ChromaVectorStore()

    @app.post("/upload_pdf")
    async def upload_pdf(file: UploadFile = File(...)):
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF allowed")

        paper_id = str(uuid4())
        save_path = DATA_DIR / f"{paper_id}.pdf"
        save_path.write_bytes(await file.read())

        pages = extract_text_from_pdf(str(save_path))
        PAPER_REGISTRY[paper_id] = {
            "filename": file.filename,
            "path": str(save_path),
            "pages": pages
        }
        save_registry()

        ids = [f"{paper_id}_{p['page_number']}" for p in pages]
        texts = [p["text"] for p in pages]
        meta = [{"paper_id": paper_id, "page": p["page_number"]} for p in pages]

        vectorstore.add_documents(ids, texts, meta)

        return {"paper_id": paper_id, "pages": len(pages)}

    @app.post("/analyze")
    def analyze(paper_id: str):
        pages = PAPER_REGISTRY.get(paper_id)
        if not pages:
            raise HTTPException(404, "Invalid paper_id")

        full_text = "\n".join([p["text"] for p in pages["pages"]])
        analysis = analyze_text(full_text)
        PAPER_REGISTRY[paper_id]["analysis"] = analysis
        save_registry()
        return analysis

    @app.get("/predict")
    def predict(paper_id: str, top_k: int = 10):
        paper = PAPER_REGISTRY.get(paper_id)
        if not paper:
            raise HTTPException(404, "Invalid paper_id")

        analysis = paper.get("analysis")
        if not analysis:
            full_text = "\n".join([p["text"] for p in paper["pages"]])
            analysis = analyze_text(full_text)

        topics = analysis.get("topics", [])
        questions = generate_questions_from_topics(topics, top_k)
        return {"paper_id": paper_id, "questions": questions}

    @app.post("/ask")
    def ask(payload: dict):
        paper_id = payload.get("paper_id")
        query = payload.get("query")

        if not paper_id or not query:
            raise HTTPException(400, "paper_id and query required")

        results = vectorstore.search(query, 4)
        return {"results": results}

    return app
