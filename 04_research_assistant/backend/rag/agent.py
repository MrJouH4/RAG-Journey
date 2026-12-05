"""07 · Agentic RAG, built as a LangGraph state machine (Corrective-RAG style).

    route ──direct──────────────────────────────► answer_direct ─► END
      │
      └─retrieve─► retrieve ─► grade ─┬─relevant──► generate ─► check_grounded ─► END
                      ▲               ├─none, retries left─► rewrite ─┐
                      └───────────────┼───────────────────────────────┘
                                      └─none, no retries──► generate (says "I don't know")
"""
from typing import Literal, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from .config import PipelineConfig
from .generator import format_context, generate, generate_direct
from .models import get_llm
from .stages import Candidate, _parse_json
from .store import DocumentStore
from .trace import Trace

ROUTE_PROMPT = ChatPromptTemplate.from_template(
    """Decide whether answering needs a search of the user's uploaded documents.
Documents available: {files}
Reply with exactly one word: "retrieve" (needs facts from documents) or "direct" (greeting, small talk,
or a general question that has nothing to do with the documents).

Question: {question}
Decision:"""
)
GRADE_PROMPT = ChatPromptTemplate.from_template(
    """For each numbered passage, decide if it contains information useful for answering the question.
Return ONLY a JSON array with the numbers of the useful passages, e.g. [1, 3]. Return [] if none are useful.

Question: {question}

Passages:
{context}

JSON:"""
)
REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """The search below found nothing useful. Rewrite it as a better search query for a document index:
use specific keywords and likely terminology, drop filler words. Reply with the query only.

Original question: {question}
Previous query: {query}
Better query:"""
)
GROUNDED_PROMPT = ChatPromptTemplate.from_template(
    """Is every factual claim in the answer supported by the context? Reply with exactly "yes" or "no".

Context:
{context}

Answer: {answer}
Supported:"""
)


class AgentState(TypedDict, total=False):
    question: str
    query: str
    retries: int
    candidates: list
    relevant: list
    result: dict


def run_agent(question: str, cfg: PipelineConfig, trace: Trace, store: DocumentStore) -> dict:
    from .pipeline import retrieve  # avoid a circular import

    base_cfg = cfg.model_copy(update={"agentic": False})
    llm = get_llm()

    def route(state: AgentState) -> AgentState:
        with trace.step("agent", "Router") as d:
            if not store.files:
                d.update(decision="direct", reason="No documents indexed.")
                return {"query": question, "retries": 0, "result": {"route": "direct"}}
            files = ", ".join(f["name"] for f in store.files)
            raw = trace.llm(ROUTE_PROMPT | llm | StrOutputParser(), {"files": files, "question": question})
            decision = "direct" if "direct" in raw.lower() and "retrieve" not in raw.lower() else "retrieve"
            d.update(decision=decision)
            return {"query": question, "retries": 0, "result": {"route": decision}}

    def do_retrieve(state: AgentState) -> AgentState:
        return {"candidates": retrieve(state["query"], base_cfg, trace, store)}

    def grade(state: AgentState) -> AgentState:
        with trace.step("agent", "Relevance grader") as d:
            cands: list[Candidate] = state["candidates"]
            if not cands:
                d.update(relevant=[], note="Nothing retrieved.")
                return {"relevant": []}
            raw = trace.llm(GRADE_PROMPT | llm | StrOutputParser(),
                            {"question": question, "context": format_context(cands)})
            try:
                keep = {int(n) for n in _parse_json(raw)}
            except Exception:
                keep = set(range(1, len(cands) + 1))  # if grading fails, don't throw context away
                d["note"] = "Grader output unreadable; kept all passages."
            relevant = [c for i, c in enumerate(cands, start=1) if i in keep]
            d.update(graded=len(cands), relevant=sorted(keep), dropped=len(cands) - len(relevant))
            return {"relevant": relevant}

    def after_grade(state: AgentState) -> Literal["generate", "rewrite"]:
        if state["relevant"] or state["retries"] >= cfg.max_retries:
            return "generate"
        return "rewrite"

    def rewrite(state: AgentState) -> AgentState:
        with trace.step("agent", "Query rewriter") as d:
            raw = trace.llm(REWRITE_PROMPT | llm | StrOutputParser(), {"question": question, "query": state["query"]})
            new_query = raw.strip().strip('"').splitlines()[0] if raw.strip() else state["query"]
            d.update(previous=state["query"], rewritten=new_query, attempt=state["retries"] + 1)
            return {"query": new_query, "retries": state["retries"] + 1}

    def do_generate(state: AgentState) -> AgentState:
        return {"result": {**state["result"], **generate(question, state["relevant"], trace)}}

    def check_grounded(state: AgentState) -> AgentState:
        result = state["result"]
        if not state["relevant"]:
            return {}
        with trace.step("agent", "Groundedness check") as d:
            raw = trace.llm(GROUNDED_PROMPT | llm | StrOutputParser(),
                            {"context": format_context(state["relevant"]), "answer": result["answer"]})
            grounded = raw.strip().lower().startswith("yes")
            d.update(grounded=grounded)
            return {"result": {**result, "grounded": grounded}}

    def answer_direct(state: AgentState) -> AgentState:
        return {"result": {**state["result"], **generate_direct(question, trace)}}

    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("retrieve", do_retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", do_generate)
    graph.add_node("check_grounded", check_grounded)
    graph.add_node("answer_direct", answer_direct)

    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda s: "answer_direct" if s["result"]["route"] == "direct" else "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade)
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "check_grounded")
    graph.add_edge("check_grounded", END)
    graph.add_edge("answer_direct", END)

    final = graph.compile().invoke({"question": question})
    return final["result"]
