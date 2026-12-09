# models/

This folder is filled by **Notebooks 3 and 4** (they run on Colab/GPU) and is required by the dashboard (`app.py`) and by Notebook 5 Part B.
Copy the folders from Colab/Drive here, keeping these names:

```
models/
├── retriever/            fine-tuned encoder + tokenizer, chunk_embeddings.npy, chunk_ids.json, retriever_config.json
├── reader/               fine-tuned (or zero-shot) QA model + tokenizer
└── pipeline_config.json  retriever/reader paths, top-k, abstention rule (logistic-regression weights, threshold)
```

The weights are not stored in the code archive because of their size (about 200 MB). If you submit a GitHub repository, use Git LFS or share a Drive link.
`chunk_ids.json` must match `data/processed/chunks.jsonl`: if you re-run Notebook 1, re-run Notebooks 3 and 4.
