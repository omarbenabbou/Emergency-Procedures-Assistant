"""
Simple test page for the Emergency Procedures Assistant.

    streamlit run simple_app.py

Type a question: the page shows the assistant's answer (or its refusal) and the passages
the retriever found, with document, page, retrieval score and the extracted span highlighted.
It uses the same pipeline as the full dashboard (src/qa_pipeline.py) and needs the models
created by Notebooks 3 and 4 in models/.
"""
import html
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import qa_pipeline as qp  # noqa: E402

CONFIG = Path(os.environ.get("EMERGENCY_QA_CONFIG", ROOT / "models" / "pipeline_config.json"))

st.set_page_config(page_title="Emergency QA – test page", page_icon="🔎", layout="centered")
st.markdown("""
<style>
  /* Theme-aware: translucent backgrounds and inherited text colour work in both light and dark mode. */
  .passage {background:rgba(128,128,128,0.08); border:1px solid rgba(128,128,128,0.25); border-radius:10px;
            padding:14px 16px; margin-bottom:12px; color:inherit; line-height:1.55;}
  .passage.best {border:1.5px solid #1f9c8a; background:rgba(31,156,138,0.10);}
  .meta {opacity:0.75; font-size:0.85rem; margin-bottom:8px;}
  .passage mark {background:#ffe066; color:#1b1f24; padding:1px 3px; border-radius:3px; font-weight:600;}
  .badge {background:#1f7a6e; color:#fff; font-size:0.75rem; padding:1px 8px; border-radius:8px; margin-left:6px; opacity:1;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the models (first run only)...")
def load(config_path: str) -> qp.Assistant:
    return qp.Assistant.from_config(ROOT, config_path)


def passage_html(c: dict, text: str, is_answer: bool) -> str:
    # Passage text, escaped so PDF symbols cannot break the page. In the passage the answer came from,
    # the extracted span is highlighted.
    a, b = c["start"], c["end"]
    if is_answer and 0 <= a < b <= len(text):
        body = html.escape(text[:a]) + "<mark>" + html.escape(text[a:b]) + "</mark>" + html.escape(text[b:])
    else:
        body = html.escape(text)
    badge = ' <span class="badge">answer taken from here</span>' if is_answer else ""
    meta = (f"#{c['rank']} · <b>{html.escape(c['source'])}</b> · page {c['page']} · "
            f"{html.escape(c['section'])} · retrieval score {c['ret']:.3f}{badge}")
    cls = "passage best" if is_answer else "passage"
    return f'<div class="{cls}"><div class="meta">{meta}</div>{body}</div>'


st.title("🔎 Emergency QA – test page")
st.caption("Ask a question about the four emergency guides. The page shows the answer and the passages the model retrieved.")

if not CONFIG.exists():
    st.error(f"No trained models found (`{CONFIG}`). Run Notebooks 3 and 4 first, and keep `models/` next to this file.")
    st.stop()
try:
    A = load(str(CONFIG))
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the models: {e}")
    st.stop()

with st.form("ask"):
    question = st.text_input("Question", placeholder="e.g. What should I do if someone is choking?")
    c1, c2 = st.columns([2, 1])
    doc = c1.selectbox("Search in", ["All documents"] + A.kb.source_names)
    k = c2.slider("Passages to show", 1, 10, 3)
    asked = st.form_submit_button("Ask", type="primary")

if asked and question.strip():
    q = question.strip()
    sources = None if doc == "All documents" else [doc]
    with st.spinner("Searching..."):
        res = A.answer(q, sources=sources)                 # answer + refusal decision (top-3, as calibrated)
        cands = A.candidates(q, res["restricted_to"] or None, k=k)   # the k passages to display

    if res["answered"]:
        st.success(f"**{res['answer']}**")
        st.caption(f"Source: {res['source']}, page {res['page']} · confidence score {res['confidence']:.2f}")
    else:
        st.warning(res["message"])
    if res["restricted_to"]:
        st.caption("Searched only in: " + ", ".join(res["restricted_to"]))

    st.subheader(f"Retrieved passages (top {len(cands)})")
    if not cands:
        st.info("No passage found in the selected document.")
    best = None
    if res["answered"]:
        best = max(res["candidates"], key=lambda c: c["margin"])["chunk_id"]
    for c in cands:
        text = A.kb.chunks[A.kb.index[c["chunk_id"]]]["text"]
        st.markdown(passage_html(c, text, is_answer=(c["chunk_id"] == best)), unsafe_allow_html=True)
    st.caption(f"Answered in {res['latency_ms']:.0f} ms. Highlighted = the exact text the answer was copied from.")
elif asked:
    st.info("Type a question first.")