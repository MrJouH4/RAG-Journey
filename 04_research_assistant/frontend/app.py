"""RAG Lab — Streamlit frontend."""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Lab", page_icon="🧪", layout="wide")

QUERY_MODES = {"none": "None", "multi_query": "Multi-query (RAG-Fusion)", "hyde": "HyDE"}
SEARCH_MODES = {"dense": "Dense (FAISS)", "bm25": "Lexical (BM25)", "hybrid": "Hybrid (RRF)"}
STAGE_ICONS = {"filter": "🏷️", "query": "✍️", "search": "🔎", "parent": "🧩", "rerank": "🎯",
               "agent": "🤖", "generate": "💬"}


# ── API helper ───────────────────────────────────────────────────────
def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=kwargs.pop("timeout", 900), **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Is the backend running?")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"API error {r.status_code}: {detail}")
        return None
    return r.json()


@st.cache_data(ttl=300)
def get_presets():
    return api("GET", "/presets") or {}


# ── Pipeline builder ─────────────────────────────────────────────────
FIELDS = ["query_mode", "search_mode", "metadata_filter", "parent_child", "rerank", "fetch_k", "top_k",
          "agentic", "max_retries"]


def apply_preset(key: str):
    preset = get_presets()[st.session_state[f"{key}_preset"]]["config"]
    for field in FIELDS:
        st.session_state[f"{key}_{field}"] = preset[field]


def pipeline_builder(key: str, default: str) -> dict:
    presets = get_presets()
    names = list(presets)
    if f"{key}_preset" not in st.session_state:
        st.session_state[f"{key}_preset"] = default
        apply_preset(key)

    st.selectbox("Preset", names, key=f"{key}_preset", on_change=apply_preset, args=(key,))
    st.caption(presets[st.session_state[f"{key}_preset"]]["description"])

    with st.expander("Customize stages", expanded=False):
        st.radio("Query transformation", list(QUERY_MODES), format_func=QUERY_MODES.get,
                 key=f"{key}_query_mode", horizontal=True)
        st.radio("Search", list(SEARCH_MODES), format_func=SEARCH_MODES.get,
                 key=f"{key}_search_mode", horizontal=True)
        c1, c2 = st.columns(2)
        c1.toggle("Self-query metadata filter", key=f"{key}_metadata_filter")
        c1.toggle("Parent-child retrieval", key=f"{key}_parent_child")
        c2.toggle("Cross-encoder rerank", key=f"{key}_rerank")
        c2.toggle("Agentic loop", key=f"{key}_agentic")
        c1, c2, c3 = st.columns(3)
        c1.slider("Candidates (fetch_k)", 2, 30, key=f"{key}_fetch_k")
        c2.slider("Context chunks (top_k)", 1, 10, key=f"{key}_top_k")
        c3.slider("Agent rewrites", 0, 3, key=f"{key}_max_retries", disabled=not st.session_state[f"{key}_agentic"])

    return {field: st.session_state[f"{key}_{field}"] for field in FIELDS}


def pipeline_diagram(cfg: dict) -> str:
    """Graphviz DOT for the active pipeline — inactive stages are greyed out."""
    stages = [
        ("filter", "Self-query\nfilter", cfg["metadata_filter"]),
        ("query", "Query\ntransform" if cfg["query_mode"] == "none"
         else QUERY_MODES[cfg["query_mode"]].replace(" (", "\n("), cfg["query_mode"] != "none"),
        ("search", SEARCH_MODES[cfg["search_mode"]].replace(" (", "\n("), True),
        ("parent", "Child → parent", cfg["parent_child"]),
        ("rerank", "Cross-encoder\nrerank", cfg["rerank"]),
        ("generate", "LLM answer\n+ citations", True),
    ]
    nodes = []
    for name, label, on in stages:
        style = 'fillcolor="#2563eb" fontcolor="white"' if on else 'fillcolor="#1e293b" fontcolor="#64748b" color="#334155"'
        nodes.append(f'{name} [label="{label}" {style}]')
    chain = " -> ".join(n for n, _, _ in stages)
    extra = ""
    if cfg["agentic"]:
        extra = ('router [label="Router" fillcolor="#7c3aed" fontcolor="white"]; '
                 'grade [label="Grade\\nchunks" fillcolor="#7c3aed" fontcolor="white"]; '
                 'router -> filter; rerank -> grade; grade -> generate; '
                 'grade -> query [label=" rewrite" style=dashed color="#7c3aed" fontcolor="#7c3aed" constraint=false]; ')
        chain = " -> ".join(["filter", "query", "search", "parent", "rerank"]) + "; generate"
    return (
        'digraph { rankdir=TB; nodesep=0.25; ranksep=0.2; bgcolor="transparent"; '
        'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10 width=1.6 height=0.45 color="#cbd5e1"]; '
        'edge [color="#94a3b8" arrowsize=0.6]; '
        + "; ".join(nodes) + "; " + extra + chain + " }"
    )


# ── Result rendering ─────────────────────────────────────────────────
def hits_frame(hits: list[dict]) -> pd.DataFrame:
    rows = [{"#": h.get("rank"), "file": h["source"], "page": h["page"], "score": h.get("score"),
             "text": h["text"]} for h in hits]
    return pd.DataFrame(rows)


def render_trace(steps: list[dict]):
    total = sum(s["ms"] for s in steps) or 1
    for s in steps:
        d = s["detail"]
        icon = STAGE_ICONS.get(s["stage"], "•")
        with st.expander(f"{icon} **{s['title']}** — {s['ms']:.0f} ms ({s['ms'] / total:.0%})"):
            if s["stage"] == "filter":
                if d.get("error"):
                    st.warning(d["error"])
                st.write("**Filters applied:**", d.get("filters") or "none")
                st.write("**Semantic query:**", d.get("semantic_query", "—"))
                with st.popover("Raw LLM output"):
                    st.json(d.get("llm_output", {}))
            elif s["stage"] == "query":
                if "queries" in d:
                    for i, q in enumerate(d["queries"]):
                        st.markdown(f"{'**original**' if i == 0 else f'variant {i}'}: {q}")
                else:
                    st.info(d.get("note", ""))
                    st.markdown(f"> {d.get('hypothetical_document', '')}")
            elif s["stage"] == "search":
                st.caption(f"Searched {d.get('searched')}")
                lists = d.get("lists", {})
                cols = st.columns(min(len(lists), 4) or 1)
                for i, (label, hits) in enumerate(lists.items()):
                    with cols[i % len(cols)]:
                        st.markdown(f"**{label}**")
                        st.dataframe(hits_frame(hits)[["#", "page", "score", "text"]], hide_index=True,
                                     height=220, width="stretch")
                if "fused" in d:
                    st.markdown("**Fused ranking (RRF)**")
                    st.caption(d["note"])
                    fused = pd.DataFrame([{"#": h["rank"], "page": h["page"], "rrf": h["score"],
                                           "ranks per list": ", ".join(f"{k}:{v}" for k, v in h["ranks"].items()),
                                           "text": h["text"]} for h in d["fused"]])
                    st.dataframe(fused, hide_index=True, width="stretch")
            elif s["stage"] == "parent":
                c1, c2 = st.columns(2)
                c1.metric("Child hits", d["children_in"])
                c2.metric("Unique parents", d["parents_out"])
                for ex in d.get("examples", []):
                    st.markdown(f"🔹 **matched child:** {ex['child']}")
                    st.markdown(f"↳ **returned parent** (p.{ex['parent']['page']}): {ex['parent']['text']}")
            elif s["stage"] == "rerank":
                st.caption(f"Cross-encoder re-scored every candidate against the original question; kept top {d.get('kept')}.")
                table = pd.DataFrame([{
                    "new #": r["after"], "was #": r["before"],
                    "move": "▲" * min(r["before"] - r["after"], 5) if r["before"] > r["after"]
                    else ("▼" if r["before"] < r["after"] else "="),
                    "page": r["page"], "score": r["score"], "text": r["text"],
                    "kept": r["after"] <= d.get("kept", 0),
                } for r in d.get("table", [])])
                st.dataframe(table, hide_index=True, width="stretch")
            else:
                st.json(d)


def render_result(result: dict, compact: bool = False):
    st.markdown(result["answer"])
    if "grounded" in result:
        st.markdown("✅ Groundedness check passed" if result["grounded"] else "⚠️ Groundedness check failed — verify the answer")
    if result.get("route") == "direct":
        st.caption("🤖 Router answered directly without retrieval.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Latency", f"{result['latency_ms'] / 1000:.2f}s")
    c2.metric("LLM calls", result["llm_calls"])
    c3.metric("Context chunks", len(result["sources"]))

    st.markdown("##### 📎 Sources")
    for s in result["sources"]:
        with st.expander(f"[{s['n']}] {s['source']} — p.{s['page']}  ·  score {s.get('score', 0):.3f}"):
            st.write(s["text"])

    st.markdown("##### 🔬 Pipeline trace")
    render_trace(result["trace"])


# ── Sidebar: documents ───────────────────────────────────────────────
with st.sidebar:
    st.title("🧪 RAG Lab")
    health = api("GET", "/")
    if health:
        st.caption(f"LLM `{health['models']['llm']}` · {health['documents']} docs · {health['chunks']} chunks")

    st.subheader("📁 Documents")
    with st.form("upload", clear_on_submit=True):
        uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
        if st.form_submit_button("Index", type="primary", width="stretch") and uploads:
            with st.spinner("Chunking, embedding and indexing…"):
                res = api("POST", "/upload", files=[("files", (f.name, f.getvalue(), "application/pdf")) for f in uploads])
            if res:
                for f in res["indexed"]:
                    st.success(f"{f['name']}: {f['pages']} pages → {f['chunks']} chunks / {f['children']} children")
                for e in res["errors"]:
                    st.warning(e)

    files = (api("GET", "/files") or {}).get("files", [])
    for f in files:
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"📄 **{f['name']}**  \n<small>{f['pages']} pages · {f['chunks']} chunks"
                    f"{' · ' + str(f['year']) if f.get('year') else ''}</small>", unsafe_allow_html=True)
        if c2.button("✕", key=f"del_{f['name']}", help=f"Remove {f['name']}"):
            api("DELETE", f"/files/{f['name']}")
            st.rerun()
    if not files:
        st.info("Upload a PDF to get started.")
    elif st.button("🗑️ Remove all", width="stretch"):
        api("DELETE", "/clear")
        st.rerun()


# ── Tabs ─────────────────────────────────────────────────────────────
tab_ask, tab_compare, tab_eval, tab_about = st.tabs(["🔬 Ask", "⚖️ Compare", "📊 Evaluate", "ℹ️ How it works"])

with tab_ask:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.markdown("#### Pipeline")
        cfg = pipeline_builder("ask", "Hybrid + Rerank")
        st.graphviz_chart(pipeline_diagram(cfg))
    with right:
        with st.form("ask_form"):
            question = st.text_input("Ask a question about your documents")
            asked = st.form_submit_button("Ask", type="primary")
        if asked and question:
            with st.spinner("Running pipeline…"):
                st.session_state.ask_result = api("POST", "/query", json={"question": question, "config": cfg})
        if st.session_state.get("ask_result"):
            render_result(st.session_state.ask_result)

with tab_compare:
    st.markdown("Run one question through two pipelines and see what each stage changes.")
    ca, cb = st.columns(2, gap="large")
    with ca:
        st.markdown("#### Pipeline A")
        cfg_a = pipeline_builder("a", "Naive RAG")
    with cb:
        st.markdown("#### Pipeline B")
        cfg_b = pipeline_builder("b", "HyDE + Hybrid + Rerank")
    with st.form("compare_form"):
        cq = st.text_input("Question")
        go = st.form_submit_button("Compare", type="primary")
    if go and cq:
        with st.spinner("Running both pipelines…"):
            st.session_state.compare_result = api("POST", "/compare",
                                                  json={"question": cq, "config_a": cfg_a, "config_b": cfg_b})
    res = st.session_state.get("compare_result")
    if res:
        ids_a = {s["id"] for s in res["a"]["sources"]}
        ids_b = {s["id"] for s in res["b"]["sources"]}
        overlap = len(ids_a & ids_b) / max(len(ids_a | ids_b), 1)
        st.info(f"**Context overlap:** {len(ids_a & ids_b)} shared chunks ({overlap:.0%} Jaccard) · "
                f"latency A {res['a']['latency_ms'] / 1000:.2f}s vs B {res['b']['latency_ms'] / 1000:.2f}s")
        ra, rb = st.columns(2, gap="large")
        with ra:
            render_result(res["a"], compact=True)
        with rb:
            render_result(res["b"], compact=True)

with tab_eval:
    st.markdown("Score pipelines with **RAGAS** on the same question set. Results are saved to a leaderboard.")
    if "eval_items" not in st.session_state:
        st.session_state.eval_items = pd.DataFrame([{"question": "", "ground_truth": ""}])

    c1, c2 = st.columns([1, 3])
    n = c1.number_input("Questions to generate", 1, 15, 5)
    if c1.button("✨ Generate test set from documents", width="stretch"):
        with st.spinner("LLM is writing question/answer pairs from random chunks…"):
            res = api("POST", "/eval/testset", json={"n": int(n)})
        if res and res.get("items"):
            st.session_state.eval_items = pd.DataFrame(res["items"], columns=["question", "ground_truth"])
        elif res is not None:
            st.warning("No questions were generated. Try again or write your own below.")
    with c2:
        edited = st.data_editor(st.session_state.eval_items, num_rows="dynamic", width="stretch",
                                key="eval_editor", column_config={
                                    "question": st.column_config.TextColumn("Question", width="medium"),
                                    "ground_truth": st.column_config.TextColumn("Ground truth", width="large")})

    chosen = st.multiselect("Pipelines to evaluate", list(get_presets()),
                            default=["Naive RAG", "Hybrid + Rerank", "HyDE + Hybrid + Rerank"])
    items = [r for r in edited.to_dict("records") if str(r.get("question") or "").strip()
             and str(r.get("ground_truth") or "").strip()]
    st.caption(f"{len(items)} questions × {len(chosen)} pipelines. Each run makes many LLM calls; "
               "on Groq's free tier expect a few minutes.")
    if st.button("Run evaluation", type="primary", disabled=not items or not chosen):
        with st.spinner("Running pipelines and RAGAS…"):
            api("POST", "/evaluate", json={"items": items, "presets": chosen})

    runs = (api("GET", "/leaderboard") or {}).get("runs", [])
    metric_cols = {m: st.column_config.ProgressColumn(m.replace("_", " ").title(), min_value=0, max_value=1, format="%.3f")
                   for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]}
    for i, run in enumerate(runs[:10]):
        with st.expander(f"🏁 {run['timestamp'].replace('T', ' ')} · {run['n_questions']} questions · "
                         f"{len(run['results'])} pipelines", expanded=i == 0):
            df = pd.DataFrame(run["results"])
            metrics = [m for m in metric_cols if m in df]
            df["mean"] = df[metrics].mean(axis=1).round(3)
            df = df.sort_values("mean", ascending=False)
            st.dataframe(
                df[["name", *metrics, "mean", "avg_latency_ms", "avg_llm_calls"]], hide_index=True,
                width="stretch",
                column_config={**metric_cols, "name": "Pipeline",
                               "mean": st.column_config.ProgressColumn("Mean", min_value=0, max_value=1, format="%.3f"),
                               "avg_latency_ms": st.column_config.NumberColumn("Avg latency", format="%d ms"),
                               "avg_llm_calls": "LLM calls / q"},
            )
            best, base = df.iloc[0], df.iloc[-1]
            if df[metrics].isna().all().all():
                st.warning("RAGAS couldn't score this run (LLM errors or rate limits). Try fewer questions.")
            elif len(df) > 1 and pd.notna(base["mean"]) and base["mean"] > 0:
                st.success(f"**{best['name']}** scored highest — mean {best['mean']:.3f} vs "
                           f"{base['mean']:.3f} for {base['name']} ({(best['mean'] / base['mean'] - 1):+.0%}).")
            st.caption("Documents: " + ", ".join(run["documents"]))

with tab_about:
    st.markdown("""
### One pipeline, every technique as a switch

| Stage | Technique | What it fixes |
|---|---|---|
| 🏷️ Filter | **Self-query** — the LLM turns "results from page 9 of the attention paper" into a metadata filter | Searching everything when the user already said where to look |
| ✍️ Query | **Multi-query / RAG-Fusion** or **HyDE** | Short or oddly-worded questions that don't match document wording |
| 🔎 Search | **Dense (FAISS)**, **BM25**, or **hybrid** fused with Reciprocal Rank Fusion | Embeddings miss exact terms; BM25 misses paraphrases |
| 🧩 Parent-child | Search 128-char children, return their 512-char parents | Small chunks match precisely but lack context |
| 🎯 Rerank | **Cross-encoder** (`ms-marco-MiniLM-L-6-v2`) reads question + chunk together | Bi-encoder similarity is a rough first pass |
| 🤖 Agentic | LangGraph loop: route → retrieve → grade → rewrite → generate → groundedness check | Bad retrieval silently producing bad answers |
| 📊 Evaluate | **RAGAS**: faithfulness, answer relevancy, context precision, context recall | "It feels better" isn't evidence |

Every answer carries a **trace** of what each stage did and how long it took, so you can see
*why* one configuration beats another — then prove it on the **Evaluate** tab.
""")
