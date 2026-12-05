"""Answer generation with numbered, checkable citations."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .models import get_llm
from .stages import Candidate
from .trace import Trace, doc_view

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a careful research assistant.
Answer using ONLY the numbered context passages. Cite passages inline like [1] or [2][3]
right after the claims they support. If the context does not contain the answer,
say "I don't know based on the uploaded documents." Be concise.

Context:
{context}"""),
    ("human", "{question}"),
])

DIRECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly research assistant. Answer briefly. "
               "If the question needs facts from the user's documents, say they should ask about them specifically."),
    ("human", "{question}"),
])


def format_context(candidates: list[Candidate]) -> str:
    return "\n\n".join(
        f"[{i}] ({c.doc.metadata.get('source')}, p.{c.doc.metadata.get('page')})\n{c.doc.page_content}"
        for i, c in enumerate(candidates, start=1)
    )


def generate(question: str, candidates: list[Candidate], trace: Trace) -> dict:
    with trace.step("generate", "Grounded generation") as d:
        if not candidates:
            answer = "I don't know based on the uploaded documents — nothing relevant was retrieved."
        else:
            chain = ANSWER_PROMPT | get_llm(temperature=0.2) | StrOutputParser()
            answer = trace.llm(chain, {"context": format_context(candidates), "question": question}).strip()
        d["context_passages"] = len(candidates)
    return {
        "answer": answer,
        "sources": [{"n": i, **doc_view(c.doc, c.score, chars=600)} for i, c in enumerate(candidates, start=1)],
        "contexts": [c.doc.page_content for c in candidates],
    }


def generate_direct(question: str, trace: Trace) -> dict:
    with trace.step("generate", "Direct answer (no retrieval)"):
        chain = DIRECT_PROMPT | get_llm(temperature=0.3) | StrOutputParser()
        answer = trace.llm(chain, {"question": question}).strip()
    return {"answer": answer, "sources": [], "contexts": []}
