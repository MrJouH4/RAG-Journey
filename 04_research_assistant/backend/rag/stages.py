"""The individual retrieval stages. Each one writes what it did into the trace."""
import json
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .models import get_cross_encoder, get_llm
from .store import DocumentStore, Predicate
from .trace import Trace, doc_view

RRF_K = 60


@dataclass
class Candidate:
    doc: Document
    score: float
    ranks: dict = field(default_factory=dict)  # list label → rank in that list


def _parse_json(text: str):
    """Pull the first JSON object/array out of an LLM reply."""
    match = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    if not match:
        raise ValueError(f"No JSON in model output: {text[:200]}")
    return json.loads(match.group(1))


# ── 06 · Self-query metadata filtering ─────────────────────────────────
FILTER_PROMPT = ChatPromptTemplate.from_template(
    """You translate a user's question into a vector-database query.
Return ONLY a JSON object with these keys:
  "query": the question rewritten without any filter words (dates, file names, page numbers),
  "source": one file name from the list below if the user clearly refers to it, else null,
  "year": an integer year if the user asks for documents from a specific year, else null,
  "page_min": integer or null, "page_max": integer or null (only if the user mentions pages).

Available files (name — title — year):
{files}

Question: {question}
JSON:"""
)


def extract_filters(question: str, store: DocumentStore, trace: Trace) -> tuple[str, Predicate | None]:
    with trace.step("filter", "Self-query metadata filter") as d:
        files = "\n".join(f"- {f['name']} — {f.get('title') or 'untitled'} — {f.get('year') or '?'}" for f in store.files)
        chain = FILTER_PROMPT | get_llm() | StrOutputParser()
        try:
            parsed = _parse_json(trace.llm(chain, {"files": files or "(none)", "question": question}))
        except Exception as exc:  # the pipeline must survive a malformed reply
            d.update(error=f"Could not parse filter ({exc}); searching without one.", filters={})
            return question, None

        names = {f["name"].lower(): f["name"] for f in store.files}
        filters = {}
        source = (parsed.get("source") or "").strip().lower()
        if source:
            match = names.get(source) or next((n for k, n in names.items() if source in k or k in source), None)
            if match:
                filters["source"] = match
        for key in ("year", "page_min", "page_max"):
            if isinstance(parsed.get(key), (int, float)):
                filters[key] = int(parsed[key])

        query = (parsed.get("query") or question).strip() or question
        d.update(llm_output=parsed, filters=filters, semantic_query=query)
        if not filters:
            return query, None

        def predicate(md: dict) -> bool:
            if "source" in filters and md.get("source") != filters["source"]:
                return False
            if "year" in filters and md.get("year") != filters["year"]:
                return False
            if "page_min" in filters and md.get("page", 0) < filters["page_min"]:
                return False
            if "page_max" in filters and md.get("page", 0) > filters["page_max"]:
                return False
            return True

        return query, predicate


# ── 03 · Query transformation ──────────────────────────────────────────
MULTI_QUERY_PROMPT = ChatPromptTemplate.from_template(
    """Write 3 different search queries that would help answer the question below.
Vary the wording and angle. One query per line, no numbering, nothing else.

Question: {question}"""
)
HYDE_PROMPT = ChatPromptTemplate.from_template(
    """Write a short, factual paragraph (about 80 words) as it might appear in a document
that answers the question. Do not mention the question itself.

Question: {question}
Paragraph:"""
)


def transform_query(question: str, mode: str, trace: Trace) -> tuple[list[str], list[str]]:
    """Return (queries for dense search, queries for BM25)."""
    if mode == "multi_query":
        with trace.step("query", "Multi-query expansion (RAG-Fusion)") as d:
            chain = MULTI_QUERY_PROMPT | get_llm(temperature=0.7) | StrOutputParser()
            raw = trace.llm(chain, {"question": question})
            variants = [re.sub(r"^[\s\-\d.)*]+", "", line).strip() for line in raw.splitlines()]
            variants = [v for v in variants if v and v.lower() != question.lower()][:3]
            queries = [question, *variants]
            d.update(queries=queries)
            return queries, queries
    if mode == "hyde":
        with trace.step("query", "HyDE hypothetical document") as d:
            chain = HYDE_PROMPT | get_llm(temperature=0.3, max_tokens=256) | StrOutputParser()
            hypothetical = trace.llm(chain, {"question": question}).strip()
            d.update(
                hypothetical_document=hypothetical,
                note="Dense search embeds the hypothetical answer; BM25 keeps the user's exact words.",
            )
            return [hypothetical], [question]
    return [question], [question]


# ── 02 · Dense / BM25 / hybrid search with Reciprocal Rank Fusion ──────
def search(store: DocumentStore, dense_qs: list[str], lexical_qs: list[str], mode: str,
           k: int, parent_child: bool, predicate: Predicate | None, trace: Trace) -> list[Candidate]:
    corpus = store.corpus(parent_child)
    unit = "child chunks" if parent_child else "chunks"
    title = {"dense": "Dense search (FAISS)", "bm25": "Lexical search (BM25)", "hybrid": "Hybrid search + RRF"}[mode]

    with trace.step("search", title) as d:
        ranked_lists: dict[str, list[tuple[Document, float]]] = {}
        many = len(dense_qs) > 1
        if mode in ("dense", "hybrid"):
            for i, q in enumerate(dense_qs):
                ranked_lists[f"dense{f' q{i + 1}' if many else ''}"] = corpus.dense(q, k, predicate)
        if mode in ("bm25", "hybrid"):
            for i, q in enumerate(lexical_qs):
                ranked_lists[f"bm25{f' q{i + 1}' if len(lexical_qs) > 1 else ''}"] = corpus.lexical(q, k, predicate)

        d["searched"] = f"{len(corpus)} {unit}" + (" (filtered)" if predicate else "")
        d["lists"] = {
            label: [doc_view(doc, score, r + 1, chars=160) for r, (doc, score) in enumerate(hits)]
            for label, hits in ranked_lists.items()
        }

        if len(ranked_lists) == 1:
            (label, hits), = ranked_lists.items()
            return [Candidate(doc, score, {label: r + 1}) for r, (doc, score) in enumerate(hits)]

        fused: dict[str, Candidate] = {}
        for label, hits in ranked_lists.items():
            for rank, (doc, _) in enumerate(hits, start=1):
                cid = doc.metadata["chunk_id"]
                cand = fused.setdefault(cid, Candidate(doc, 0.0))
                cand.score += 1 / (RRF_K + rank)
                cand.ranks[label] = rank
        result = sorted(fused.values(), key=lambda c: -c.score)[:k]
        d["fused"] = [{**doc_view(c.doc, c.score, i + 1, chars=160), "ranks": c.ranks} for i, c in enumerate(result)]
        d["note"] = f"RRF score = Σ 1/({RRF_K} + rank) over every list a chunk appears in."
        return result


# ── 05 · Parent-child expansion ────────────────────────────────────────
def expand_to_parents(store: DocumentStore, candidates: list[Candidate], k: int, trace: Trace) -> list[Candidate]:
    with trace.step("parent", "Child → parent expansion") as d:
        parents: dict[str, Candidate] = {}
        examples = []
        for cand in candidates:
            pid = cand.doc.metadata.get("parent_id")
            parent = store.chunks.get(pid) if pid else None
            if parent is None or pid in parents:
                continue
            parents[pid] = Candidate(parent, cand.score, cand.ranks)
            if len(examples) < 3:
                examples.append({"child": " ".join(cand.doc.page_content.split()), "parent": doc_view(parent, chars=400)})
            if len(parents) >= k:
                break
        result = list(parents.values())
        d.update(children_in=len(candidates), parents_out=len(result), examples=examples)
        return result


# ── 01 · Cross-encoder reranking ───────────────────────────────────────
def rerank(question: str, candidates: list[Candidate], top_k: int, trace: Trace) -> list[Candidate]:
    with trace.step("rerank", "Cross-encoder rerank") as d:
        if not candidates:
            return []
        scores = get_cross_encoder().predict([(question, c.doc.page_content) for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        d["table"] = [
            {**doc_view(candidates[i].doc, float(scores[i]), chars=140), "before": i + 1, "after": new + 1}
            for new, i in enumerate(order)
        ]
        d["kept"] = min(top_k, len(order))
        return [Candidate(candidates[i].doc, float(scores[i]), candidates[i].ranks) for i in order[:top_k]]
