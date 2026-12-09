# Emergency Procedures Assistant

Question-answering assistant over four emergency-procedure guides (Hawaii DOE, Ogden-Weber Technical College, Lee College, NIH).
Mini Project 3, M2 SDSI - Deep Learning, University of Constantine 2.

**Behaviour:** the assistant answers in English, quotes the sentence the answer comes from, and gives the document and page.
When the guides do not contain a reliable answer it says so instead of inventing one.

## Pipeline

```
question -> institution detection -> retriever (PyTorch bi-encoder, contrastive fine-tuning) -> top-3 passages
         -> extractive reader (span + no-answer margin) -> abstention rule (logistic regression) -> answer / refusal
```

## Project structure

```
data/raw_pdfs/            the four guides
data/processed/           chunks, QA dataset (train/val/test), reader data, synthetic pairs
notebooks/                01 data preparation   02 QA dataset   03 retriever training   04 reader + abstention   05 final evaluation
src/qa_pipeline.py        inference code shared by Notebook 5 and the dashboard
app.py                    Streamlit dashboard
models/                   retriever/, reader/, pipeline_config.json   (created by Notebooks 3-4; see below)
results/                  metrics (json), manual review, figures
report/                   report.tex (LaTeX source), report.pdf (compiled), figures/
```

## How to reproduce

| Step | Notebook | Needs GPU? | Output |
|---|---|---|---|
| 1 | `01_data_preparation.ipynb` | no | cleaned text, 236 passages |
| 2 | `02_qa_dataset.ipynb` | no | labelled questions, leak-free split, BM25 baseline |
| 3 | `03_train_retriever.ipynb` | recommended (Colab T4) | `models/retriever/`, `results/retriever_results.json` |
| 4 | `04_reader_and_abstention.ipynb` | recommended | `models/reader/`, `models/pipeline_config.json`, `results/pipeline_results.json` |
| 5 | `05_final_evaluation.ipynb` | no (CPU, a few minutes) | confidence intervals, error analysis, figures |

```bash
pip install -r requirements.txt
jupyter notebook            # run the notebooks in order (Colab instructions are in the first cells)
streamlit run app.py        # dashboard (needs models/ from Notebooks 3-4)
```

Every notebook has a `SMOKE_TEST` flag: `True` runs a tiny random model offline in seconds, only to check that the code runs (metrics are meaningless).

## Report (LaTeX)

```bash
cd report
pdflatex report.tex && pdflatex report.tex     # or: latexmk -pdf report.tex   (also works on Overleaf: upload the report/ folder)
```
Figures are read from `report/figures/` (copy the PNGs produced by Notebook 5 there). Items in red `[TODO]` need your input.

## Dashboard

* **Ask**: answer + evidence sentence + document/page + the cited page of the original PDF with the answer highlighted + confidence score; honest refusal with the closest passage; a *Compare all four documents* mode, because the guides can disagree.
* **Evaluate predictions**: runs the labelled questions through the assistant and shows every prediction, the outcome category and aggregate metrics.
* Sidebar: restrict the search to one document, and a *strictness* slider that shifts the answer/refuse threshold.

## Results

All numbers, confidence intervals and the error analysis are in `results/` and `notebooks/05_final_evaluation.ipynb`.
Evaluation sets are small (about 25 answerable and 6 unanswerable questions each for validation and test), so differences of a few points are not significant; the notebooks quantify this.

## Use of generative AI (course rule)

Generative AI was used for: code drafting and debugging (all notebooks, `src/qa_pipeline.py`, `app.py`), drafting of the question set and answer spans
(then verified automatically against the documents), and explanations. The exact prompts are listed in the project report.
Pretrained models used: `sentence-transformers/all-MiniLM-L6-v2` (encoder) and `deepset/minilm-uncased-squad2` (reader initialisation).

## Limitations

Only four US documents (institution-specific numbers); an extractive reader cannot combine two passages; small evaluation sets; questions were written
by the authors while reading the guides (lexical overlap flatters keyword baselines); the confidence score is a ranking score, not a probability.
Not a substitute for official emergency guidance.
