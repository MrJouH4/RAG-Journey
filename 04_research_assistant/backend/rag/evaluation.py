"""04 · Evaluation: synthetic test sets, RAGAS scoring per config, and a leaderboard."""
import json
import random
import uuid
from datetime import datetime, timezone
from math import isnan
from statistics import fmean

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import PipelineConfig
from .models import get_embeddings, get_llm
from .pipeline import run
from .stages import _parse_json
from .store import DATA_DIR, store

LEADERBOARD = DATA_DIR / "leaderboard.json"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

TESTSET_PROMPT = ChatPromptTemplate.from_template(
    """Write one question that a reader could ask about the passage below, and its answer.
The question must be answerable from the passage alone and must not say "the passage".
Return ONLY JSON: {{"question": "...", "ground_truth": "..."}}

Passage:
{passage}

JSON:"""
)


def generate_testset(n: int, seed: int | None = None) -> list[dict]:
    """Ask the LLM to write question/answer pairs from randomly sampled chunks."""
    pool = [d for d in store.chunks.docs if len(d.page_content) > 250]
    if not pool:
        raise ValueError("Upload a PDF first.")
    rng = random.Random(seed)
    chain = TESTSET_PROMPT | get_llm(temperature=0.5, max_tokens=300) | StrOutputParser()
    items = []
    for doc in rng.sample(pool, min(n, len(pool))):
        # Provider errors (bad key, rate limit) propagate so the API can report them;
        # only a malformed reply for one passage is skipped.
        reply = chain.invoke({"passage": doc.page_content})
        try:
            qa = _parse_json(reply)
        except ValueError:
            continue
        if isinstance(qa, dict) and qa.get("question") and qa.get("ground_truth"):
            items.append({
                "question": str(qa["question"]).strip(),
                "ground_truth": str(qa["ground_truth"]).strip(),
                "source": f"{doc.metadata.get('source')} p.{doc.metadata.get('page')}",
            })
    if not items:
        raise ValueError("The LLM did not return any usable question/answer pairs. Try again.")
    return items


def _mean(values) -> float | None:
    clean = [float(v) for v in values if v is not None and not isnan(float(v))]
    return round(fmean(clean), 3) if clean else None


def _ragas_scores(samples: list[dict]) -> dict:
    from ragas import EvaluationDataset, evaluate
    # Import the wrappers from ragas' own modules: ragas.integrations.langchain still
    # imports `langchain.chains`, which no longer exists in LangChain 1.x.
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, Faithfulness, LLMContextRecall
    from ragas.run_config import RunConfig

    result = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        # Groq returns one generation per request, so answer relevancy uses strictness=1.
        metrics=[Faithfulness(), AnswerRelevancy(strictness=1), ContextPrecision(), LLMContextRecall()],
        llm=LangchainLLMWrapper(get_llm()),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        run_config=RunConfig(timeout=120, max_retries=4, max_wait=30, max_workers=2),
        show_progress=False,
        allow_nest_asyncio=False,
    )
    return {m: _mean(result[m]) for m in METRICS}


def evaluate_configs(items: list[dict], configs: dict[str, PipelineConfig]) -> dict:
    rows = []
    for name, cfg in configs.items():
        samples, latencies, calls, per_question = [], [], [], []
        for item in items:
            out = run(item["question"], cfg)
            latencies.append(out["latency_ms"])
            calls.append(out["llm_calls"])
            samples.append({
                "user_input": item["question"],
                "response": out["answer"],
                # RAGAS needs at least one context string per sample.
                "retrieved_contexts": out["contexts"] or [""],
                "reference": item["ground_truth"],
            })
            per_question.append({"question": item["question"], "answer": out["answer"]})
        rows.append({
            "name": name,
            "config": cfg.model_dump(),
            **_ragas_scores(samples),
            "avg_latency_ms": round(fmean(latencies)),
            "avg_llm_calls": round(fmean(calls), 1),
            "answers": per_question,
        })

    run_record = {
        "id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_questions": len(items),
        "documents": [f["name"] for f in store.files],
        "results": rows,
    }
    history = load_leaderboard()
    history.insert(0, run_record)
    LEADERBOARD.write_text(json.dumps(history[:50], indent=2))
    return run_record


def load_leaderboard() -> list[dict]:
    return json.loads(LEADERBOARD.read_text()) if LEADERBOARD.exists() else []
