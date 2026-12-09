"""
Emergency Procedures Assistant - demonstration dashboard.

    streamlit run app.py

Tab 1  Ask         : ask a question, get the answer with its evidence, source and page - or an honest refusal.
Tab 2  Evaluate    : run the whole labelled question set through the assistant and inspect every prediction.
Tab 3  How it works: pipeline, models, limits.

All the logic lives in src/qa_pipeline.py (the same code Notebook 5 evaluates).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import qa_pipeline as qp  # noqa: E402

def _ver(v: str) -> tuple:
    return tuple(int(x) for x in v.split(".")[:2] if x.isdigit())


# Streamlit >= 1.50 uses width="stretch"; older versions use **STRETCH.
STRETCH = {"width": "stretch"} if _ver(st.__version__) >= (1, 50) else {"use_container_width": True}

CONFIG = Path(os.environ.get("EMERGENCY_QA_CONFIG", ROOT / "models" / "pipeline_config.json"))
ALL_DOCS = "All documents (detect institution from the question)"

EXAMPLES = [
    "What is the recommended compression rate for hands-only CPR?",
    "How many back blows should I give to a choking person?",
    "What should I do if I receive a bomb threat?",
    "What number should I call for campus security?",
    "What should I do during an earthquake?",
    "How do I treat a snake bite?",
    "What is the capital of France?",
]

st.set_page_config(page_title="Emergency Procedures Assistant", page_icon="🚨", layout="wide")


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the retriever and the reader (first run only)...")
def load_assistant(config_path: str) -> qp.Assistant:
    return qp.Assistant.from_config(ROOT, config_path)


def with_strictness(base: qp.Assistant, delta: float) -> qp.Assistant:
    # A lightweight copy whose decision threshold is shifted: the loaded models are shared, nothing is reloaded.
    params = {**base.params, "thr": base.params["thr"] + delta}
    return qp.Assistant(base.kb, base.retriever, base.reader, params, base.topk, base.refusal)


if not CONFIG.exists():
    st.error(f"Configuration file not found: `{CONFIG}`")
    st.markdown(
        "Run Notebooks 3 and 4 first. They create `models/retriever/`, `models/reader/` and `models/pipeline_config.json`. "
        "Keep the project structure (`data/`, `models/`, `src/`) next to `app.py`."
    )
    st.stop()

try:
    BASE = load_assistant(str(CONFIG))
except Exception as e:  # noqa: BLE001 - show a readable message instead of a stack trace
    st.error(f"Could not load the assistant: {e}")
    st.stop()

CFG = json.load(open(CONFIG))


# ----------------------------------------------------------------------------------------------
# sidebar
# ----------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    scope = st.selectbox(
        "Search in", [ALL_DOCS] + BASE.kb.source_names,
        help="The four guides come from different institutions and sometimes disagree (phone numbers, procedures). "
             "Pick one to search only that guide. By default, an institution named in the question is detected automatically.",
    )
    strictness = st.slider(
        "Strictness", -3.0, 3.0, 0.0, 0.1,
        help="Shifts the answer/refuse threshold. Higher = refuses more often (fewer wrong answers, more 'no answer'). "
             "0 is the value calibrated in Notebook 4.",
    )
    st.divider()
    st.caption(f"Retriever: **{CFG['retriever']}** · Reader: **{CFG['reader']}** · Rule: **{CFG['strategy']}** · top-k: **{CFG['topk']}**")
    st.caption(f"Device: `{BASE.reader.device}`")
    if CFG.get("smoke_test"):
        st.warning("These are tiny random SMOKE-TEST models: answers are meaningless.")

A = with_strictness(BASE, strictness)
SOURCES = None if scope == ALL_DOCS else [scope]

# ----------------------------------------------------------------------------------------------
# header
# ----------------------------------------------------------------------------------------------
st.title("🚨 Emergency Procedures Assistant")
# st.caption("Answers come **only** from four emergency-procedure guides (Hawaii DOE, Ogden-Weber Technical College, Lee College, NIH). "
#            "If the guides do not contain a reliable answer, the assistant says so instead of inventing one.")
# st.info("University project demo - **not** a substitute for official guidance. The guides are US documents (phone numbers and procedures are "
#         "institution-specific). In a real emergency call your local emergency number.", icon="⚠️")

tab_ask, tab_eval, tab_how = st.tabs(["💬 Ask", "📊 Evaluate predictions", "ℹ️ How it works"])


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def show_answer(res: dict, heading: str | None = None) -> None:
    if heading:
        st.subheader(heading)
    if res["answered"]:
        st.success(f"**{res['answer']}**")
        st.markdown(f"> {res['evidence']}")
        st.caption(f"📄 **{res['source']}** · page {res['page']} · section “{res['section']}”")
        st.progress(min(max(res["confidence"], 0.0), 1.0), text=f"Confidence score {res['confidence']:.2f}  (a ranking score, not a probability)")
    else:
        st.warning(res.get("message", BASE.refusal))
        if res.get("closest_passage"):
            with st.expander("Closest passage found (shown for transparency; it was judged NOT to answer the question)"):
                st.caption(f"{res['source']} · page {res['page']} · section “{res['section']}”")
                st.write(res["closest_passage"])
    if res.get("restricted_to"):
        st.caption("🔎 Searched only in: " + ", ".join(res["restricted_to"]))


def candidates_table(res: dict) -> pd.DataFrame:
    return pd.DataFrame([{"rank": c["rank"], "document": c["source"], "page": c["page"], "section": c["section"],
                          "retrieval score": round(c["ret"], 3), "reader margin": round(c["margin"], 2), "extracted span": c["text"]}
                         for c in res["candidates"]])


def set_question(q: str) -> None:
    st.session_state["question"] = q


@st.cache_data(show_spinner=False)
def page_png(source: str, page: int, answer: str, evidence: str):
    return qp.render_page(ROOT, source, page, [answer, evidence])


def show_source_page(res: dict) -> None:
    # The cited page of the ORIGINAL PDF with the answer highlighted: the user can verify the answer at the source.
    with st.expander("📄 View the cited page in the original PDF"):
        try:
            png, shown, found = page_png(res["source"], res["page"], res["answer"], res["evidence"])
            st.image(png, caption=f"{res['source']} · page {shown}" + (" · answer highlighted" if found else ""))
        except Exception as e:  # noqa: BLE001
            st.caption(f"Original PDF not available ({e}). Keep the PDFs in data/raw_pdfs/ next to app.py.")


# ----------------------------------------------------------------------------------------------
# tab 1: ask
# ----------------------------------------------------------------------------------------------
with tab_ask:
    st.text_input("Your question", key="question", placeholder="e.g. What should I do if someone is choking?")
    st.caption("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        col.button(ex if len(ex) < 34 else ex[:31] + "…", key=f"ex_{ex}", help=ex, on_click=set_question, args=(ex,), **STRETCH)

    mode = st.radio("Mode", ["Single best answer", "Compare all four documents"], horizontal=True,
                    help="Compare mode runs the whole pipeline once per document, because institutions can give different answers.")
    q = st.session_state.get("question", "").strip()

    if q:
        if mode == "Single best answer":
            with st.spinner("Searching the guides..."):
                res = A.answer(q, sources=SOURCES, auto_detect=True)
            show_answer(res)
            if res["answered"]:
                show_source_page(res)
            st.caption(f"⏱ {res['latency_ms']:.0f} ms")
            with st.expander("Passages retrieved and read (top-k)"):
                st.dataframe(candidates_table(res), **STRETCH, hide_index=True)
            with st.expander("Raw output (JSON)"):
                st.json({k: v for k, v in res.items() if k != "closest_passage"})
        else:
            with st.spinner("Searching each guide..."):
                by_src = A.answer_by_source(q)
            n_ok = sum(r["answered"] for r in by_src.values())
            st.caption(f"{n_ok} of {len(by_src)} documents contain a reliable answer.")
            for col, (src, r) in zip(st.columns(len(by_src)), by_src.items()):
                with col:
                    st.markdown(f"##### {src}")
                    if r["answered"]:
                        st.success(f"**{r['answer']}**")
                        st.caption(f"page {r['page']} · {r['section']}")
                        st.caption(f"score {r['confidence']:.2f}")
                        with st.expander("Evidence"):
                            st.write(r["evidence"])
                    else:
                        st.info("No reliable answer in this document.")
    else:
        st.info("Type a question above or click an example.")


# ----------------------------------------------------------------------------------------------
# tab 2: evaluate
# ----------------------------------------------------------------------------------------------
def outcome(row: dict, res: dict, f1: float) -> str:
    if not row["answerable"]:
        return "false answer (should refuse)" if res["answered"] else "correct refusal"
    if not res["answered"]:
        return "refused (over-caution)"
    return "correct (F1 ≥ 0.5)" if f1 >= 0.5 else "answered, low F1"


@st.cache_data(show_spinner=False)
def load_split(split: str) -> list[dict]:
    return [json.loads(line) for line in open(ROOT / "data" / "processed" / f"qa_{split}.jsonl", encoding="utf-8")]


with tab_eval:
    st.markdown("Runs the labelled questions of the project through the assistant **with the current settings** (sidebar) and compares every "
                "prediction with the gold answer. *Unanswerable* questions are the ones the guides cannot answer: the right behaviour is to refuse.")
    c1, c2 = st.columns([2, 1])
    splits = c1.multiselect("Question sets", ["val", "test", "train"], default=["val", "test"],
                            help="'train' questions were used to train the models, so results on them are optimistic.")
    auto = c2.checkbox("Detect institution from the question", value=SOURCES is None, disabled=SOURCES is not None)
    st.caption("Note: the deployed abstention threshold was calibrated on val+test (Notebook 4), so the refusal behaviour here is "
               "in-sample. The honest held-out evaluation, with confidence intervals, is Notebook 5.")

    if st.button("▶ Run evaluation", type="primary", disabled=not splits):
        rows = [dict(r, split=s) for s in splits for r in load_split(s)]
        bar, out = st.progress(0.0, text="Evaluating..."), []
        for i, row in enumerate(rows):
            res = A.answer(row["question"], sources=SOURCES, auto_detect=auto)
            f1 = qp.f1_score(res["answer"], row["answer"]) if (row["answerable"] and res["answered"]) else 0.0
            out.append({"split": row["split"], "question": row["question"],
                        "type": "answerable" if row["answerable"] else f"unanswerable ({row.get('unans_type')})",
                        "gold answer": row["answer"] if row["answerable"] else "",
                        "prediction": res.get("answer", "— refused —"), "answered": res["answered"], "F1": round(f1, 2),
                        "document": res["source"] if res["answered"] else "", "page": res["page"] if res["answered"] else None,
                        "confidence": res["confidence"], "outcome": outcome(row, res, f1), "_answerable": row["answerable"]})
            bar.progress((i + 1) / len(rows), text=f"Evaluating... {i + 1}/{len(rows)}")
        bar.empty()
        st.session_state["eval_df"] = pd.DataFrame(out)

    df = st.session_state.get("eval_df")
    if df is not None and len(df):
        ans, un = df[df["_answerable"]], df[~df["_answerable"]]
        given = ans[ans["answered"]]
        sys_score = np.mean([(r["F1"] if r["answered"] else 0.0) if r["_answerable"] else float(not r["answered"]) for _, r in df.iterrows()])
        m = st.columns(5)
        m[0].metric("Questions", len(df), help=f"{len(ans)} answerable, {len(un)} unanswerable")
        m[1].metric("Answerable answered", f"{ans['answered'].mean():.0%}" if len(ans) else "–")
        m[2].metric("F1 when answered", f"{given['F1'].mean():.2f}" if len(given) else "–")
        m[3].metric("False-answer rate", f"{un['answered'].mean():.0%}" if len(un) else "–",
                    help="Share of unanswerable questions the assistant answered anyway (lower is better).")
        m[4].metric("System score", f"{sys_score:.2f}", help="Per question: F1 if answerable and answered; 1 if unanswerable and refused; else 0.")

        st.bar_chart(df["outcome"].value_counts(), horizontal=True)
        flt = st.multiselect("Filter by outcome", sorted(df["outcome"].unique()), default=[])
        view = df[df["outcome"].isin(flt)] if flt else df
        st.dataframe(view.drop(columns=["_answerable"]), **STRETCH, hide_index=True)
        st.download_button("⬇ Download results (CSV)", df.drop(columns=["_answerable"]).to_csv(index=False).encode("utf-8-sig"),
                           "dashboard_evaluation.csv", "text/csv")
    else:
        st.info("Press **Run evaluation** to start.")


# ----------------------------------------------------------------------------------------------
# tab 3: how it works
# ----------------------------------------------------------------------------------------------
with tab_how:
    st.markdown(
        f"""
**Pipeline**

1. **Institution detection** - if the question names an institution (e.g. “at the Liberty Center”, “NIH staff”), only that guide is searched.
2. **Retriever** ({CFG['retriever']}) - a transformer encoder (fine-tuned with a contrastive loss in PyTorch) embeds the question and every passage; the top-{CFG['topk']} passages are kept.
3. **Reader** ({CFG['reader']}) - an *extractive* question-answering model reads each passage and proposes an answer **span copied from the text**, plus a “no answer” score.
4. **Abstention rule** ({CFG['strategy']}) - a small logistic regression combines the retrieval score and the reader's margin. Below the threshold the assistant refuses.
5. **Answer** - the span, the sentence it comes from, the document and the page.

**Why extractive?** The assistant cannot write text that is not in the guides, so every answer is traceable to a page. Its failures are *measurable* (wrong passage, wrong span, wrong institution) instead of invisible hallucinations.

**Limits**

- It only knows these four documents (about 240 passages) and cannot combine information from two passages.
- Answers can come from a different institution than the one you mean. Use the *Search in* selector or *Compare all four documents*.
- The confidence score ranks answers, it is **not** a probability.
- Evaluated on a small set of questions: see `results/` and Notebook 5 for intervals and the error analysis.
"""
    )
    st.json({k: v for k, v in CFG.items() if k != "abstention_params"}, expanded=False)
