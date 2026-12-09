"""
Emergency Procedures Assistant - demonstration dashboard.

    streamlit run app.py

Tab 1  Ask         : ask a question, get the answer with its evidence, source and page - or an honest refusal.
Tab 2  Evaluate    : run the whole labelled question set through the assistant and inspect every prediction.
Tab 3  How it works: pipeline, models, limits.

All the logic lives in src/qa_pipeline.py (the same code Notebook 5 evaluates).
The look (colours, fonts) is set in .streamlit/config.toml; the CSS below only adds what the theme
cannot do: the background, the header, and the load animations.
"""
from __future__ import annotations

import html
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

CONFIG = Path(os.environ.get("EMERGENCY_QA_CONFIG", ROOT / "models" / "pipeline_config.json"))
ALL_DOCS = "All documents (detect institution from the question)"
MODE_SINGLE, MODE_COMPARE = "Single best answer", "Compare all four documents"

EXAMPLES = [
    "What is the recommended compression rate for hands-only CPR?",
    "How many back blows should I give to a choking person?",
    "What should I do if I receive a bomb threat?",
    "What number should I call for campus security?",
    "What should I do during an earthquake?",
    "How do I treat a snake bite?",
    "What is the capital of France?",
]

st.set_page_config(page_title="Emergency Procedures Assistant", page_icon=":material/emergency:", layout="wide")


# ----------------------------------------------------------------------------------------------
# style: background, header, motion (colours and fonts come from .streamlit/config.toml)
# ----------------------------------------------------------------------------------------------
st.html("""
<style>
:root {
  --paper: #F2ECDF; --ink: #1A1612; --signal: #D9381E; --exit: #0E7A4A; --amber: #F2B705; --rule: #CBBFA6;
  --display: "Big Shoulders Display", "Arial Narrow", sans-serif;
  --mono: "Martian Mono", ui-monospace, monospace;
}

/* Atmosphere: drafting-paper grid, a warm signal glow top-right, a faint green glow bottom-left. */
.stApp {
  background:
    radial-gradient(1100px 520px at 92% -8%, rgba(217, 56, 30, .13), transparent 62%),
    radial-gradient(900px 480px at -8% 108%, rgba(14, 122, 74, .10), transparent 60%),
    linear-gradient(rgba(26, 22, 18, .05) 1px, transparent 1px) 0 0 / 26px 26px,
    linear-gradient(90deg, rgba(26, 22, 18, .05) 1px, transparent 1px) 0 0 / 26px 26px,
    var(--paper);
}
.stApp header { background: transparent; }

/* ---------- header ---------- */
.hero { position: relative; padding: 1.6rem 0 1.4rem; margin-bottom: .4rem; border-bottom: 2px solid var(--ink); }
.hero .tape {
  height: 12px; margin-bottom: 1.3rem;
  background: repeating-linear-gradient(-45deg, var(--ink) 0 14px, var(--amber) 14px 28px);
  background-size: 40px 40px; animation: tape 1.6s linear infinite, wipe .9s cubic-bezier(.7, 0, .2, 1) both;
}
.hero .eyebrow {
  font-family: var(--mono); font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: var(--signal);
  display: flex; align-items: center; gap: .6rem;
}
.hero .eyebrow .beacon {
  width: 9px; height: 9px; border-radius: 50%; background: var(--signal);
  box-shadow: 0 0 0 0 rgba(217, 56, 30, .6); animation: beacon 1.8s ease-out infinite;
}
.hero .title {
  font-family: var(--display); font-weight: 900; text-transform: uppercase; color: var(--ink);
  font-size: clamp(2.8rem, 6.4vw, 5.6rem); line-height: .86; letter-spacing: -.01em; margin: .55rem 0 .8rem;
}
.hero .title em { font-style: normal; color: var(--signal); }
.hero .tag { max-width: 46rem; font-size: 1.08rem; line-height: 1.5; color: #4A4136; margin: 0; }
.hero .specs { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.1rem; }
.hero .specs span {
  font-family: var(--mono); font-size: .68rem; letter-spacing: .06em; text-transform: uppercase;
  border: 1px solid var(--ink); padding: .32rem .6rem; background: rgba(255, 255, 255, .35);
}
.hero .specs b { color: var(--signal); font-weight: 600; }
.hero .specs .warn { background: var(--amber); }

/* ---------- staggered page load ---------- */
.hero .eyebrow { animation: rise .6s .15s both; }
.hero .title   { animation: rise .7s .25s both; }
.hero .tag     { animation: rise .7s .38s both; }
.hero .specs   { animation: rise .7s .50s both; }
.st-key-stage  { animation: rise .8s .65s both; }

/* ---------- tabs: signage labels ---------- */
.st-key-stage [role="tab"] p {
  font-family: var(--display); font-weight: 800; font-size: 1.15rem; letter-spacing: .07em; text-transform: uppercase;
}

/* ---------- question box ---------- */
.st-key-question input { font-size: 1.2rem; padding-top: .85rem; padding-bottom: .85rem; }

/* ---------- example questions: index-card tags ---------- */
.st-key-examples button {
  font-family: var(--mono); font-size: .7rem; background: rgba(255, 255, 255, .4);
  border: 1px dashed #9C8F78; transition: transform .15s ease, border-color .15s ease, background .15s ease;
}
.st-key-examples button:hover { transform: translateY(-2px); border: 1px solid var(--signal); background: #fff; }

/* ---------- answer / refusal cards ---------- */
.st-key-answer_card, .st-key-refusal_card {
  background: rgba(255, 255, 255, .55); border-left: 7px solid var(--exit); padding: 1.1rem 1.3rem 1rem;
  box-shadow: 6px 6px 0 rgba(26, 22, 18, .9); animation: stamp .45s cubic-bezier(.2, 1.4, .4, 1) both;
}
.st-key-refusal_card { border-left-color: var(--amber); }
.st-key-answer_card blockquote { border-left-color: var(--exit); font-size: 1.02rem; }

/* compare mode: one card per guide, dealt out one after the other */
[class*="st-key-src_"] { background: rgba(255, 255, 255, .45); animation: rise .5s both; }
.st-key-src_1 { animation-delay: .08s; } .st-key-src_2 { animation-delay: .16s; } .st-key-src_3 { animation-delay: .24s; }

/* metrics on the evaluation tab */
.st-key-kpis [data-testid="stMetricValue"] { font-family: var(--display); font-size: 2.4rem; }

@keyframes rise   { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes wipe   { from { clip-path: inset(0 100% 0 0); } to { clip-path: inset(0 0 0 0); } }
@keyframes tape   { to { background-position: 40px 0; } }
@keyframes beacon { 70% { box-shadow: 0 0 0 10px rgba(217, 56, 30, 0); } 100% { box-shadow: 0 0 0 0 rgba(217, 56, 30, 0); } }
@keyframes stamp  { from { opacity: 0; transform: scale(.97) translate(-6px, -6px); box-shadow: 0 0 0 rgba(26, 22, 18, 0); } }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
""")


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
    st.error(
        "Run Notebooks 3 and 4 first. They create `models/retriever/`, `models/reader/` and `models/pipeline_config.json`. "
        "Keep the project structure (`data/`, `models/`, `src/`) next to `app.py`.",
        title=f"Configuration file not found: {CONFIG}",
    )
    st.stop()

try:
    BASE = load_assistant(str(CONFIG))
except Exception as e:  # noqa: BLE001 - show a readable message instead of a stack trace
    st.error(str(e), title="Could not load the assistant")
    st.stop()

CFG = json.load(open(CONFIG))


# ----------------------------------------------------------------------------------------------
# sidebar
# ----------------------------------------------------------------------------------------------
with st.sidebar:
    st.header(":material/tune: Settings")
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
def spec(label: str, value) -> str:
    return f"<span>{html.escape(label)} <b>{html.escape(str(value))}</b></span>"


specs = "".join([
    spec("Guides", len(BASE.kb.source_names)),
    spec("Retriever", CFG["retriever"]),
    spec("Reader", CFG["reader"]),
    spec("Top-k", CFG["topk"]),
    spec("Rule", CFG["strategy"]),
])
if strictness:
    specs += f'<span class="warn">Strictness <b>{strictness:+.1f}</b></span>'

st.html(f"""
<div class="hero">
  <div class="tape"></div>
  <div class="eyebrow"><span class="beacon"></span>Field manual · extractive QA · every answer traceable to a page</div>
  <div class="title">Emergency procedures<br><em>assistant</em></div>
  <p class="tag">Answers are copied word for word from the emergency guides, with the source document and page.
     When the guides don't hold a reliable answer, it says so instead of guessing.</p>
  <div class="specs">{specs}</div>
</div>
""")

stage = st.container(key="stage")
with stage:
    tab_ask, tab_eval, tab_how = st.tabs([":material/forum: Ask", ":material/fact_check: Evaluate predictions",
                                          ":material/schema: How it works"])


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def show_answer(res: dict) -> None:
    if res["answered"]:
        with st.container(key="answer_card"):
            st.success(f"**{res['answer']}**", title="Answer", icon=":material/check_circle:")
            st.markdown(f"> {res['evidence']}")
            st.caption(f":material/description: **{res['source']}** · page {res['page']} · section “{res['section']}”")
            st.progress(min(max(res["confidence"], 0.0), 1.0),
                        text=f"Confidence score {res['confidence']:.2f}  (a ranking score, not a probability)")
    else:
        with st.container(key="refusal_card"):
            st.warning(res.get("message", BASE.refusal), title="No reliable answer in the guides", icon=":material/block:")
            if res.get("closest_passage"):
                with st.expander("Closest passage found (shown for transparency; it was judged NOT to answer the question)"):
                    st.caption(f"{res['source']} · page {res['page']} · section “{res['section']}”")
                    st.write(res["closest_passage"])
    if res.get("restricted_to"):
        st.caption(":material/filter_alt: Searched only in: " + ", ".join(res["restricted_to"]))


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
    with st.expander(":material/picture_as_pdf: View the cited page in the original PDF"):
        try:
            png, shown, found = page_png(res["source"], res["page"], res["answer"], res["evidence"])
            st.image(png, caption=f"{res['source']} · page {shown}" + (" · answer highlighted" if found else ""),
                     alt=f"Page {shown} of {res['source']}")
        except Exception as e:  # noqa: BLE001
            st.caption(f"Original PDF not available ({e}). Keep the PDFs in data/raw_pdfs/ next to app.py.")


# ----------------------------------------------------------------------------------------------
# tab 1: ask
# ----------------------------------------------------------------------------------------------
with tab_ask:
    st.text_input("Your question", key="question", placeholder="e.g. What should I do if someone is choking?")
    st.caption("Try an example:")
    with st.container(horizontal=True, key="examples"):
        for ex in EXAMPLES:
            st.button(ex, key=f"ex_{ex}", on_click=set_question, args=(ex,))

    mode = st.segmented_control(
        "Mode", [MODE_SINGLE, MODE_COMPARE], default=MODE_SINGLE, required=True, key="mode",
        help="Compare mode runs the whole pipeline once per document, because institutions can give different answers.",
    )
    q = st.session_state.get("question", "").strip()

    if q:
        if mode == MODE_SINGLE:
            with st.spinner("Searching the guides..."):
                res = A.answer(q, sources=SOURCES, auto_detect=True)
            show_answer(res)
            if res["answered"]:
                show_source_page(res)
            st.caption(f":material/timer: {res['latency_ms']:.0f} ms")
            with st.expander("Passages retrieved and read (top-k)"):
                st.dataframe(candidates_table(res), hide_index=True, alt="Passages retrieved and read for this question")
            with st.expander("Raw output (JSON)"):
                st.json({k: v for k, v in res.items() if k != "closest_passage"})
        else:
            with st.spinner("Searching each guide..."):
                by_src = A.answer_by_source(q)
            n_ok = sum(r["answered"] for r in by_src.values())
            st.caption(f"{n_ok} of {len(by_src)} documents contain a reliable answer.")
            for i, (col, (src, r)) in enumerate(zip(st.columns(len(by_src)), by_src.items())):
                with col, st.container(border=True, height="stretch", key=f"src_{i}"):
                    st.markdown(f"##### {src}")
                    if r["answered"]:
                        st.success(f"**{r['answer']}**", icon=":material/check_circle:")
                        st.caption(f"page {r['page']} · {r['section']}")
                        st.caption(f"score {r['confidence']:.2f}")
                        with st.expander("Evidence"):
                            st.write(r["evidence"])
                    else:
                        st.info("No reliable answer in this document.", icon=":material/block:")
    else:
        st.info("Type a question above or click an example.", icon=":material/arrow_upward:")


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
    with st.container(horizontal=True, vertical_alignment="bottom"):
        splits = st.pills("Question sets", ["val", "test", "train"], default=["val", "test"], selection_mode="multi",
                          help="'train' questions were used to train the models, so results on them are optimistic.")
        auto = st.checkbox("Detect institution from the question", value=SOURCES is None, disabled=SOURCES is not None)
    st.caption("Note: the deployed abstention threshold was calibrated on val+test (Notebook 4), so the refusal behaviour here is "
               "in-sample. The honest held-out evaluation, with confidence intervals, is Notebook 5.")

    if st.button("Run evaluation", type="primary", icon=":material/play_arrow:", disabled=not splits):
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
        with st.container(horizontal=True, key="kpis"):
            st.metric("Questions", len(df), help=f"{len(ans)} answerable, {len(un)} unanswerable", border=True)
            st.metric("Answerable answered", f"{ans['answered'].mean():.0%}" if len(ans) else "–", border=True)
            st.metric("F1 when answered", f"{given['F1'].mean():.2f}" if len(given) else "–", border=True)
            st.metric("False-answer rate", f"{un['answered'].mean():.0%}" if len(un) else "–", border=True,
                      help="Share of unanswerable questions the assistant answered anyway (lower is better).")
            st.metric("System score", f"{sys_score:.2f}", border=True,
                      help="Per question: F1 if answerable and answered; 1 if unanswerable and refused; else 0.")

        st.bar_chart(df["outcome"].value_counts(), horizontal=True, alt="Number of questions per outcome")
        flt = st.multiselect("Filter by outcome", sorted(df["outcome"].unique()), default=[])
        view = df[df["outcome"].isin(flt)] if flt else df
        st.dataframe(view.drop(columns=["_answerable"]), hide_index=True, alt="Every evaluated question with its prediction")
        st.download_button("Download results (CSV)", df.drop(columns=["_answerable"]).to_csv(index=False).encode("utf-8-sig"),
                           "dashboard_evaluation.csv", "text/csv", icon=":material/download:")
    else:
        st.info("Press **Run evaluation** to start.", icon=":material/play_arrow:")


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
