"""Records what every pipeline stage did, so the UI can show its work."""
from contextlib import contextmanager
from time import perf_counter

from langchain_core.documents import Document


class Trace:
    def __init__(self):
        self.steps: list[dict] = []
        self.llm_calls = 0

    @contextmanager
    def step(self, stage: str, title: str):
        entry = {"stage": stage, "title": title, "detail": {}, "ms": 0.0}
        start = perf_counter()
        try:
            yield entry["detail"]
        finally:
            entry["ms"] = round((perf_counter() - start) * 1000, 1)
            self.steps.append(entry)

    def llm(self, chain, inputs: dict):
        """Invoke an LLM chain and count the call."""
        self.llm_calls += 1
        return chain.invoke(inputs)


def doc_view(doc: Document, score: float | None = None, rank: int | None = None, chars: int = 280) -> dict:
    text = " ".join(doc.page_content.split())
    view = {
        "id": doc.metadata.get("chunk_id"),
        "source": doc.metadata.get("source", "?"),
        "page": doc.metadata.get("page", "?"),
        "text": text if len(text) <= chars else text[:chars] + "…",
    }
    if score is not None:
        view["score"] = round(float(score), 4)
    if rank is not None:
        view["rank"] = rank
    return view
