"""
Shared inference code for the Emergency Procedures Assistant.

Used by Notebook 5 (final evaluation) and by the Streamlit dashboard, so both run exactly the same pipeline:

    question -> (institution detection) -> retriever (top-k passages) -> extractive reader (span + no-answer margin)
             -> abstention rule (answer / "I couldn't find a reliable answer") -> answer + evidence + source + page

Everything is configured from models/pipeline_config.json, written by Notebook 4.
"""
from __future__ import annotations

import json
import math
import re
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoModelForQuestionAnswering, AutoTokenizer

REFUSAL = "I couldn't find a reliable answer to this question in the available documents."

# ----------------------------------------------------------------------------------------------
# text utilities
# ----------------------------------------------------------------------------------------------
STOP = set((
    "a an the and or of to in on at for is are was were be been do does did how what when where who why which "
    "i you he she it we they my your his her our their this that these those with without from by as if then than "
    "can should would could will shall may might must not no yes me us them there here about into over after "
    "before during"
).split())


def tokenize(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


_BULLET_PREFIX = re.compile(r"^(?:[o•●▪◦○➢➤·\-–]\s+)+")


def clean_answer(text: str) -> str:
    # Some PDFs use the letter 'o' as a hollow bullet: it leaks into extracted spans ("o Write a note ...").
    return _BULLET_PREFIX.sub("", text.strip()).strip()


_SENT_SPLIT = re.compile(r"(?<=[.!?:])\s+|\s+-\s+")


def evidence_sentence(text: str, start: int, end: int) -> str:
    bounds, last = [], 0
    for m in _SENT_SPLIT.finditer(text):
        bounds.append((last, m.start()))
        last = m.end()
    bounds.append((last, len(text)))
    for a, b in bounds:
        if a <= start < b or a < end <= b:
            return clean_answer(text[a:b])
    return clean_answer(text[max(0, start - 80): end + 80])


# ----------------------------------------------------------------------------------------------
# institution detection (multi-document handling)
# ----------------------------------------------------------------------------------------------
SOURCE_ALIASES = {
    "Hawaii DOE": [r"hawai", r"\bdoe\b", r"honolulu", r"\boahu\b", r"\bhiosh\b"],
    "Ogden-Weber Technical College": [r"\bogden", r"\bweber\b", r"\botech\b"],
    "Lee College": [r"lee college", r"baytown", r"mcnair", r"liberty center", r"huntsville", r"navigator alert", r"\btexas\b"],
    "NIH": [r"\bnih\b", r"national institutes? of health"],
}


def detect_sources(question: str) -> list[str]:
    # Institutions explicitly named in the question (empty list = none named).
    return [s for s, pats in SOURCE_ALIASES.items() if any(re.search(p, question, re.I) for p in pats)]


# ----------------------------------------------------------------------------------------------
# knowledge base and retrievers
# ----------------------------------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self, root):
        self.root = Path(root)
        path = self.root / "data" / "processed" / "chunks.jsonl"
        self.chunks = [json.loads(line) for line in open(path, encoding="utf-8")]
        self.ids = [c["id"] for c in self.chunks]
        self.index = {cid: i for i, cid in enumerate(self.ids)}
        self.sources = np.array([c["source"] for c in self.chunks])
        self.source_names = sorted({c["source"] for c in self.chunks})

    def mask(self, sources) -> np.ndarray:
        if not sources:
            return np.ones(len(self.chunks), bool)
        return np.isin(self.sources, list(sources))

    def source_of(self, chunk_id: str) -> str:
        return self.chunks[self.index[chunk_id]]["source"]


class _Retriever:
    name = "retriever"

    def scores(self, q: str) -> np.ndarray:  # one score per chunk
        raise NotImplementedError

    def search(self, q: str, k: int = 3, sources=None):
        s = self.scores(q).astype(float)
        s = np.where(self.kb.mask(sources), s, -np.inf)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if np.isfinite(s[i])]


class BM25Retriever(_Retriever):
    name = "BM25"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in kb.chunks])

    def scores(self, q):
        return self.bm25.get_scores(tokenize(q))


class DenseRetriever(_Retriever):
    name = "Dense"

    def __init__(self, kb, encoder, tok, prefix, max_len_q, max_len_p, C, device):
        self.kb, self.encoder, self.tok, self.prefix = kb, encoder, tok, prefix
        self.max_len_q, self.max_len_p, self.C, self.device = max_len_q, max_len_p, C, device
        self._cache: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _embed(self, texts, max_len, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = self.encoder(input_ids=b["input_ids"].to(self.device), attention_mask=b["attention_mask"].to(self.device)).last_hidden_state
            m = b["attention_mask"].to(self.device).unsqueeze(-1).to(h.dtype)
            out.append(F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1).float().cpu())
        return torch.cat(out).numpy()

    @classmethod
    def from_dir(cls, kb, directory, device=None):
        directory, device = Path(directory), device or get_device()
        cfg = json.load(open(directory / "retriever_config.json"))
        assert json.load(open(directory / "chunk_ids.json")) == kb.ids, "chunks.jsonl changed since Notebook 3: re-run Notebooks 3 and 4"
        tok = AutoTokenizer.from_pretrained(str(directory))
        enc = AutoModel.from_pretrained(str(directory)).to(device).eval()
        C = np.load(directory / "chunk_embeddings.npy")
        return cls(kb, enc, tok, cfg["query_prefix"], cfg["max_len_q"], cfg["max_len_p"], C, device)

    @classmethod
    def from_base(cls, kb, name, prefix="", max_len_q=64, max_len_p=320, device=None):
        # The original pretrained encoder (no fine-tuning): needs internet the first time.
        device = device or get_device()
        tok, enc = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()
        r = cls(kb, enc, tok, prefix, max_len_q, max_len_p, None, device)
        r.C = r._embed([c["text"] for c in kb.chunks], max_len_p)
        return r

    def scores(self, q):
        if q not in self._cache:
            e = self._embed([self.prefix + q], self.max_len_q)[0]
            self._cache[q] = self.C @ e
        return self._cache[q]


# ----------------------------------------------------------------------------------------------
# extractive reader (span + no-answer margin)
# ----------------------------------------------------------------------------------------------
class Reader:
    def __init__(self, tok, model, device, max_len=384, stride=128, max_ans=40):
        self.tok, self.model, self.device = tok, model, device
        self.max_len, self.stride, self.max_ans = max_len, stride, max_ans
        self.cache: dict[tuple, dict] = {}

    @classmethod
    def from_dir(cls, path, max_len=384, stride=128, max_ans=40, device=None):
        device = device or get_device()
        tok = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForQuestionAnswering.from_pretrained(str(path)).to(device).eval()
        return cls(tok, model, device, max_len, stride, max_ans)

    def _features(self, pairs):
        enc = self.tok([q for q, _ in pairs], [c for _, c in pairs], truncation="only_second", max_length=self.max_len,
                       stride=self.stride, return_overflowing_tokens=True, return_offsets_mapping=True)
        feats = []
        for i in range(len(enc["input_ids"])):
            seq, offs = enc.sequence_ids(i), enc["offset_mapping"][i]
            f = {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                 "ex": enc["overflow_to_sample_mapping"][i],
                 "offsets": [o if seq[k] == 1 else None for k, o in enumerate(offs)]}
            if "token_type_ids" in enc:
                f["token_type_ids"] = enc["token_type_ids"][i]
            feats.append(f)
        return feats

    def _collate(self, batch):
        L = max(len(f["input_ids"]) for f in batch)
        pad = lambda seq, v: seq + [v] * (L - len(seq))
        out = {"input_ids": torch.tensor([pad(f["input_ids"], self.tok.pad_token_id) for f in batch]),
               "attention_mask": torch.tensor([pad(f["attention_mask"], 0) for f in batch])}
        if "token_type_ids" in batch[0]:
            out["token_type_ids"] = torch.tensor([pad(f["token_type_ids"], 0) for f in batch])
        return {k: v.to(self.device) for k, v in out.items()}

    @torch.no_grad()
    def _predict_uncached(self, pairs, bs):
        feats = self._features(pairs)
        res = [{"span": -1e9, "null": 1e9, "start": 0, "end": 0} for _ in pairs]
        for i in range(0, len(feats), bs):
            batch = feats[i:i + bs]
            out = self.model(**self._collate(batch))
            SL, EL = out.start_logits.float().cpu().numpy(), out.end_logits.float().cpu().numpy()
            for b, f in enumerate(batch):
                n = len(f["input_ids"])
                s, e = SL[b, :n], EL[b, :n]
                r = res[f["ex"]]
                r["null"] = min(r["null"], float(s[0] + e[0]))
                best, span = -1e9, None
                for a in np.argsort(-s)[:20]:
                    if f["offsets"][a] is None:
                        continue
                    for z in np.argsort(-e)[:20]:
                        if f["offsets"][z] is None or z < a or z - a + 1 > self.max_ans:
                            continue
                        if s[a] + e[z] > best:
                            best, span = float(s[a] + e[z]), (f["offsets"][a][0], f["offsets"][z][1])
                if span and best > r["span"]:
                    r.update(span=best, start=span[0], end=span[1])
        for r, (q, c) in zip(res, pairs):
            if r["span"] > -1e8:
                a, b = r["start"], r["end"]
                while a > 0 and c[a - 1].isalnum() and c[a].isalnum():
                    a -= 1                                    # never cut a word in half
                while 0 < b < len(c) and c[b - 1].isalnum() and c[b].isalnum():
                    b += 1
                r["start"], r["end"] = a, b
                r["text"] = clean_answer(c[a:b])
                r["margin"] = r["span"] - r["null"]
            else:
                r["text"], r["margin"] = "", -1e3
        return res

    def predict(self, pairs, bs=16):
        pairs = [tuple(p) for p in pairs]
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if todo:
            for p, r in zip(todo, self._predict_uncached(todo, bs)):
                self.cache[p] = r
        return [self.cache[p] for p in pairs]


# ----------------------------------------------------------------------------------------------
# abstention / calibration (same maths as Notebook 4)
# ----------------------------------------------------------------------------------------------
def feats_of(recs) -> np.ndarray:
    return np.array([[r["ret_top"], r["margin"]] for r in recs], dtype=np.float64)


def per_question_scores(recs, answered) -> np.ndarray:
    # answerable: F1 of the answer if given (0 if refused); unanswerable: 1 if refused, 0 if answered
    return np.array([(r["f1"] if a else 0.0) if r["answerable"] else float(not a) for r, a in zip(recs, answered)])


def sys_score(recs, answered) -> float:
    return float(per_question_scores(recs, answered).mean())


def plateau_middle(values, scores):
    m = max(scores)
    ok = [v for v, s in zip(values, scores) if s >= m - 1e-12]
    return float(np.median(ok)), m


def fit_logreg(X, y, l2=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    pos = yt.mean().clamp(1e-3, 1 - 1e-3)
    wts = torch.where(yt == 1, 0.5 / pos, 0.5 / (1 - pos))          # class-balanced
    w = torch.zeros(Xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (wts * F.binary_cross_entropy_with_logits(Xt @ w + b, yt, reduction="none")).mean() + l2 * (w ** 2).sum() / len(yt)
        loss.backward()
        return loss

    opt.step(closure)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.detach().tolist(), "b": float(b.item())}


def conf_scores(params, X) -> np.ndarray:
    kind = params["kind"]
    if kind == "retrieval":
        return X[:, 0]
    if kind == "margin":
        return X[:, 1]
    if kind == "combined":
        Z = (X - np.array(params["lr"]["mu"])) / np.array(params["lr"]["sd"])
        return Z @ np.array(params["lr"]["w"]) + params["lr"]["b"]
    return np.zeros(len(X))


def fit_strategy(kind, recs):
    X, y = feats_of(recs), np.array([r["answerable"] for r in recs], dtype=float)
    params = {"kind": kind}
    if kind == "none":
        params["thr"] = -np.inf
        return params
    if kind == "combined":
        params["lr"] = fit_logreg(X, y)
    s = conf_scores(params, X)
    u = np.unique(s)
    cands = np.r_[u[0] - 1, (u[:-1] + u[1:]) / 2, u[-1] + 1]
    params["thr"], _ = plateau_middle(cands, [sys_score(recs, s > t) for t in cands])
    return params


def decide(params, recs) -> np.ndarray:
    return conf_scores(params, feats_of(recs)) > params["thr"]


# ----------------------------------------------------------------------------------------------
# evaluation helper (what Notebook 4 called run_pipeline)
# ----------------------------------------------------------------------------------------------
def run_pipeline(kb, rows, retriever, reader, topk=3, filter_sources=False):
    # rows: qa rows (answerable or not). Returns one record per question with the abstention features.
    recs = []
    for r in rows:
        srcs = detect_sources(r["question"]) if filter_sources else None
        hits = retriever.search(r["question"], topk, srcs or None)
        reads = reader.predict([(r["question"], kb.chunks[i]["text"]) for i, _ in hits])
        cands = [{"rank": n + 1, "chunk_id": kb.ids[i], "ret": s, **rd} for n, ((i, s), rd) in enumerate(zip(hits, reads))]
        if not cands:
            recs.append({"id": r["id"], "question": r["question"], "answerable": r["answerable"], "unans_type": r.get("unans_type"),
                         "ret_top": -1.0, "margin": -1e3, "text": "", "best": None, "cands": [], "f1": 0.0, "em": 0.0,
                         "hit": False, "best_in_gold": False, "top1_in_gold": False})
            continue
        best = max(cands, key=lambda c: c["margin"])
        rec = {"id": r["id"], "question": r["question"], "answerable": r["answerable"], "unans_type": r.get("unans_type"),
               "ret_top": hits[0][1], "margin": best["margin"], "text": best["text"], "best": best, "cands": cands,
               "f1": 0.0, "em": 0.0, "hit": False, "best_in_gold": False, "top1_in_gold": False}
        if r["answerable"]:
            gold = set(r["gold_chunk_ids"])
            rec["f1"], rec["em"] = f1_score(best["text"], r["answer"]), exact_match(best["text"], r["answer"])
            rec["hit"] = any(c["chunk_id"] in gold for c in cands)
            rec["best_in_gold"] = best["chunk_id"] in gold
            rec["top1_in_gold"] = cands[0]["chunk_id"] in gold
        recs.append(rec)
    return recs


def gold_rank(scores: np.ndarray, gold_idx: set[int]):
    order = np.argsort(-scores)
    return next((p for p, j in enumerate(order, 1) if j in gold_idx), None)


# ----------------------------------------------------------------------------------------------
# the assistant
# ----------------------------------------------------------------------------------------------
class Assistant:
    def __init__(self, kb, retriever, reader, params, topk=3, refusal=REFUSAL):
        self.kb, self.retriever, self.reader = kb, retriever, reader
        self.params, self.topk, self.refusal = params, topk, refusal

    @classmethod
    def from_config(cls, root, config_path=None, device=None):
        root = Path(root)
        config_path = Path(config_path) if config_path else root / "models" / "pipeline_config.json"
        cfg = json.load(open(config_path))
        kb = KnowledgeBase(root)
        retr = DenseRetriever.from_dir(kb, root / cfg["retriever_dir"], device) if cfg["retriever"] == "Dense" else BM25Retriever(kb)
        reader = Reader.from_dir(root / cfg["reader_dir"], cfg["max_len"], cfg["stride"], cfg["max_answer_tokens"], device)
        return cls(kb, retr, reader, cfg["abstention_params"], cfg["topk"], cfg.get("refusal_message", REFUSAL))

    def candidates(self, question, sources=None, k=None):
        hits = self.retriever.search(question, k or self.topk, sources)
        reads = self.reader.predict([(question, self.kb.chunks[i]["text"]) for i, _ in hits])
        out = []
        for n, ((i, s), rd) in enumerate(zip(hits, reads), 1):
            ch = self.kb.chunks[i]
            out.append({"rank": n, "chunk_id": ch["id"], "source": ch["source"], "page": ch["page"], "section": ch["section"],
                        "ret": s, "text": rd["text"], "start": rd["start"], "end": rd["end"], "margin": rd["margin"]})
        return out

    def answer(self, question, sources=None, auto_detect=True):
        # sources: restrict to these documents (e.g. from a dashboard dropdown).
        # auto_detect: if no restriction is given, institutions named in the question restrict the search.
        t0 = time.perf_counter()
        restrict = list(sources) if sources else (detect_sources(question) if auto_detect else [])
        cands = self.candidates(question, restrict or None)
        base = {"question": question, "restricted_to": restrict, "candidates": cands}
        if not cands:
            return {**base, "answered": False, "confidence": 0.0, "logit": float("-inf"), "message": self.refusal,
                    "latency_ms": 1000 * (time.perf_counter() - t0)}
        best = max(cands, key=lambda c: c["margin"])
        logit = float(conf_scores(self.params, np.array([[cands[0]["ret"], best["margin"]]]))[0])
        thr = self.params["thr"]
        answered = bool(logit > thr)
        # confidence score: 0.5 exactly at the decision threshold (a ranking score, NOT a calibrated probability)
        z = logit - (thr if np.isfinite(thr) else 0.0)
        conf = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))   # stable sigmoid: no overflow
        ch = self.kb.chunks[self.kb.index[best["chunk_id"]]]
        out = {**base, "answered": answered, "confidence": round(conf, 3), "logit": round(logit, 3),
               "source": best["source"], "page": best["page"], "section": best["section"], "closest_passage": ch["text"]}
        if answered:
            out.update(answer=best["text"], evidence=evidence_sentence(ch["text"], best["start"], best["end"]))
        else:
            out.update(message=self.refusal)
        out["latency_ms"] = 1000 * (time.perf_counter() - t0)
        return out

    def answer_by_source(self, question):
        # One answer per document: the four guides sometimes disagree (phone numbers, procedures), so show each side.
        return {s: self.answer(question, sources=[s]) for s in self.kb.source_names}


# ----------------------------------------------------------------------------------------------
# showing the cited page of the original PDF, with the answer highlighted
# ----------------------------------------------------------------------------------------------
SOURCE_FILES = {
    "Hawaii DOE": "Emergency_Procedures_Guide.pdf",
    "Ogden-Weber Technical College": "Emergency-Procedures-Guide.pdf",
    "Lee College": "er-procedures-guidelines.pdf",
    "NIH": "Workplace-Emergency-Procedures.pdf",
}


def _variants(t: str) -> list[str]:
    # PDFs use typographic dashes/apostrophes that our cleaned text turned into ASCII ones.
    return list(dict.fromkeys([t, t.replace("-", "\u2013"), t.replace("'", "\u2019")]))


def _highlight_candidates(texts) -> list[str]:
    cands = []
    for t in texts:
        t = " ".join((t or "").split())
        if len(t) >= 3:
            cands += _variants(t)
    for t in texts:                                  # shorter fragments as a fallback (line breaks, cleaned characters)
        w = " ".join((t or "").split()).split()
        if len(w) > 6:
            cands += _variants(" ".join(w[:6])) + _variants(" ".join(w[-5:]))
    return list(dict.fromkeys(cands))


def render_page(root, source: str, page: int, highlight=(), dpi: int = 110):
    """PNG bytes of a PDF page with the first matching text highlighted.
    Returns (png_bytes, page_shown, highlighted). The passage may continue on the next page, so page+1 is tried too."""
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF
        import fitz
    path = Path(root) / "data" / "raw_pdfs" / SOURCE_FILES[source]
    with fitz.open(path) as doc:
        for p in (page, page + 1):
            if not (1 <= p <= len(doc)):
                continue
            pg = doc[p - 1]
            for text in _highlight_candidates(highlight):
                rects = pg.search_for(text)
                if rects:
                    for r in rects[:6]:
                        pg.add_highlight_annot(r)
                    return pg.get_pixmap(dpi=dpi).tobytes("png"), p, True
        return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png"), page, False
