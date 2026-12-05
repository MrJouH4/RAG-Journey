"""RAG Lab API: one configurable pipeline, with traces, comparisons and evaluation."""
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from rag import evaluation, models  # noqa: E402
from rag.config import PRESETS, PipelineConfig  # noqa: E402
from rag.pipeline import run  # noqa: E402
from rag.store import UPLOAD_DIR, store  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load indexes and warm models once, so the first query isn't slow.
    store.load()
    models.get_embeddings()
    models.get_cross_encoder()
    yield


app = FastAPI(
    title="RAG Lab API",
    description="Every retrieval technique as a switch: query transformation, hybrid search, "
                "metadata filtering, parent-child, reranking and agentic RAG — with traces and RAGAS evaluation.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(Exception)
async def llm_errors(request: Request, exc: Exception):
    """Turn LLM-provider failures into readable errors instead of a bare 500."""
    import groq

    if isinstance(exc, groq.AuthenticationError):
        msg = "The LLM provider rejected the API key. Set a valid GROQ_API_KEY in .env and restart the API."
        return JSONResponse(status_code=502, content={"detail": msg})
    if isinstance(exc, groq.RateLimitError):
        return JSONResponse(status_code=429, content={"detail": "LLM rate limit reached. Wait a minute and retry."})
    if isinstance(exc, groq.APIError):
        return JSONResponse(status_code=502, content={"detail": f"LLM provider error: {exc}"})
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


# ── Schemas ──────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    config: PipelineConfig = PipelineConfig()


class CompareRequest(BaseModel):
    question: str = Field(min_length=1)
    config_a: PipelineConfig
    config_b: PipelineConfig


class TestsetRequest(BaseModel):
    n: int = Field(5, ge=1, le=15)
    seed: int | None = None


class EvalItem(BaseModel):
    question: str = Field(min_length=1)
    ground_truth: str = Field(min_length=1)


class EvalRequest(BaseModel):
    items: list[EvalItem] = Field(min_length=1, max_length=20)
    presets: list[str] = Field(default_factory=list)
    custom: dict[str, PipelineConfig] = Field(default_factory=dict)


def _require_documents():
    if not store.files:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Upload a PDF first.")


# ── System ───────────────────────────────────────────────────────────
@app.get("/")
def health():
    return {
        "status": "ok",
        "documents": len(store.files),
        "chunks": len(store.chunks),
        "models": {"llm": models.LLM_MODEL, "embeddings": models.EMBED_MODEL, "reranker": models.RERANK_MODEL},
    }


@app.get("/presets")
def presets():
    return {name: {"config": cfg.model_dump(), "description": desc} for name, (cfg, desc) in PRESETS.items()}


# ── Documents ────────────────────────────────────────────────────────
@app.get("/files")
def list_files():
    return {"files": store.files}


@app.post("/upload")
def upload(files: list[UploadFile] = File(...)):
    indexed, errors = [], []
    for f in files:
        name = Path(f.filename or "").name
        if not name.lower().endswith(".pdf"):
            errors.append(f"{name or 'file'}: only PDF files are supported.")
            continue
        path = UPLOAD_DIR / name
        with open(path, "wb") as out:
            shutil.copyfileobj(f.file, out)
        try:
            indexed.append(store.ingest_pdf(path))
        except ValueError as exc:
            path.unlink(missing_ok=True)
            errors.append(str(exc))
    if not indexed and errors:
        raise HTTPException(status_code=400, detail=" ".join(errors))
    return {"indexed": indexed, "errors": errors}


@app.delete("/files/{filename}")
def delete_file(filename: str):
    if not store.delete_file(filename):
        raise HTTPException(status_code=404, detail=f"{filename} is not indexed.")
    return {"deleted": filename}


@app.delete("/clear")
def clear():
    store.clear()
    return {"message": "All documents and indexes removed."}


# ── RAG ──────────────────────────────────────────────────────────────
@app.post("/query")
def query(request: QueryRequest):
    if not request.config.agentic:
        _require_documents()
    return run(request.question, request.config)


@app.post("/compare")
def compare(request: CompareRequest):
    _require_documents()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(run, request.question, request.config_a)
        b = pool.submit(run, request.question, request.config_b)
        return {"a": a.result(), "b": b.result()}


# ── Evaluation ───────────────────────────────────────────────────────
@app.post("/eval/testset")
def testset(request: TestsetRequest):
    _require_documents()
    try:
        return {"items": evaluation.generate_testset(request.n, request.seed)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/evaluate")
def evaluate(request: EvalRequest):
    _require_documents()
    unknown = [p for p in request.presets if p not in PRESETS]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown presets: {unknown}")
    configs = {name: PRESETS[name][0] for name in request.presets} | request.custom
    if not configs:
        raise HTTPException(status_code=422, detail="Pick at least one pipeline to evaluate.")
    return evaluation.evaluate_configs([i.model_dump() for i in request.items], configs)


@app.get("/leaderboard")
def leaderboard():
    return {"runs": evaluation.load_leaderboard()}
