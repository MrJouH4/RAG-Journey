"""Heavy models are loaded once per process and reused by every request."""
import os
from functools import lru_cache

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
# gpt-oss models think before answering; "low" keeps pipeline steps fast and cheap.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    # Normalised vectors let us turn FAISS L2 distance into cosine similarity.
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.0, max_tokens: int = 1024):
    from langchain_groq import ChatGroq

    extra = {}
    if "gpt-oss" in LLM_MODEL:
        extra["reasoning_effort"] = REASONING_EFFORT
        max_tokens += 768  # reasoning tokens count against the output budget
    return ChatGroq(
        model=LLM_MODEL,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        **extra,
    )
