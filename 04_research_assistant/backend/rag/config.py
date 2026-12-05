"""Pipeline configuration: every technique from 02_advanced is a switch here."""
from typing import Literal

from pydantic import BaseModel, Field

QueryMode = Literal["none", "multi_query", "hyde"]
SearchMode = Literal["dense", "bm25", "hybrid"]


class PipelineConfig(BaseModel):
    # 03 · Query transformation
    query_mode: QueryMode = Field("none", description="none | multi_query (RAG-Fusion) | hyde")
    # 02 · Hybrid search
    search_mode: SearchMode = Field("hybrid", description="dense (FAISS) | bm25 | hybrid (RRF)")
    # 06 · Metadata filtering (LLM self-query)
    metadata_filter: bool = False
    # 05 · Parent-child retrieval
    parent_child: bool = False
    # 01 · Cross-encoder reranking
    rerank: bool = True
    fetch_k: int = Field(10, ge=1, le=50, description="Candidates retrieved before reranking")
    top_k: int = Field(4, ge=1, le=20, description="Chunks passed to the LLM")
    # 07 · Agentic RAG (route → retrieve → grade → rewrite loop → generate → groundedness)
    agentic: bool = False
    max_retries: int = Field(1, ge=0, le=3, description="Query rewrites allowed in agentic mode")


PRESETS: dict[str, tuple[PipelineConfig, str]] = {
    "Naive RAG": (
        PipelineConfig(search_mode="dense", rerank=False),
        "Dense FAISS search, top-k straight into the LLM. The baseline.",
    ),
    "Hybrid": (
        PipelineConfig(search_mode="hybrid", rerank=False),
        "BM25 + FAISS fused with Reciprocal Rank Fusion.",
    ),
    "Hybrid + Rerank": (
        PipelineConfig(search_mode="hybrid", rerank=True),
        "Hybrid candidates re-scored by a cross-encoder.",
    ),
    "HyDE + Hybrid + Rerank": (
        PipelineConfig(query_mode="hyde", search_mode="hybrid", rerank=True),
        "Dense search uses a hypothetical answer; BM25 keeps the original words.",
    ),
    "RAG-Fusion": (
        PipelineConfig(query_mode="multi_query", search_mode="hybrid", rerank=True),
        "LLM writes query variants; every variant's results are fused with RRF.",
    ),
    "Parent-Child + Rerank": (
        PipelineConfig(parent_child=True, search_mode="hybrid", rerank=True),
        "Search small child chunks for precision, return their parent chunks for context.",
    ),
    "Self-Query Filter": (
        PipelineConfig(metadata_filter=True, search_mode="hybrid", rerank=True),
        "LLM extracts file / page / year filters from the question before searching.",
    ),
    "Agentic (CRAG-style)": (
        PipelineConfig(agentic=True, search_mode="hybrid", rerank=True),
        "Routes, grades retrieved chunks, rewrites the query if needed, checks groundedness.",
    ),
}
