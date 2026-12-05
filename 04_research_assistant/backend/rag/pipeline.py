"""Assembles the stages chosen in a PipelineConfig into one run."""
from time import perf_counter

from .config import PipelineConfig
from .generator import generate
from .stages import Candidate, expand_to_parents, extract_filters, rerank, search, transform_query
from .store import DocumentStore, store as default_store
from .trace import Trace


def retrieve(question: str, cfg: PipelineConfig, trace: Trace, store: DocumentStore = default_store) -> list[Candidate]:
    query, predicate = question, None
    if cfg.metadata_filter:
        query, predicate = extract_filters(question, store, trace)

    dense_qs, lexical_qs = transform_query(query, cfg.query_mode, trace)

    # Children are small, so fetch more of them to end up with enough distinct parents.
    k = cfg.fetch_k * 3 if cfg.parent_child else cfg.fetch_k
    candidates = search(store, dense_qs, lexical_qs, cfg.search_mode, k, cfg.parent_child, predicate, trace)

    if cfg.parent_child:
        candidates = expand_to_parents(store, candidates, cfg.fetch_k, trace)

    if cfg.rerank:
        # Rerank against the user's real question, never the HyDE text or a variant.
        return rerank(question, candidates, cfg.top_k, trace)
    return candidates[: cfg.top_k]


def run(question: str, cfg: PipelineConfig, store: DocumentStore = default_store) -> dict:
    trace = Trace()
    start = perf_counter()
    if cfg.agentic:
        from .agent import run_agent

        result = run_agent(question, cfg, trace, store)
    else:
        result = generate(question, retrieve(question, cfg, trace, store), trace)
    return {
        **result,
        "trace": trace.steps,
        "latency_ms": round((perf_counter() - start) * 1000),
        "llm_calls": trace.llm_calls,
        "config": cfg.model_dump(),
    }
