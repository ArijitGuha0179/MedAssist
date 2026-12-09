# MediAssist: Evaluation Results

## Eval set (`eval/queries.json`)
60 questions, written in patient language (not copied from the docs).


## 1. Retriever evaluation

Command: `python -m eval.eval_retrieval --k 4`

### Baseline Retrieval
**Setup:** Chroma vector search · `all-MiniLM-L6-v2` (384-d, normalized) · Markdown splitter, chunk 500 / overlap 100 (75 chunks) · no query translation, no re-ranking.

| k | hit@k | MRR | recall@k | MAP |
|---|---|---|---|---|
| 1 | 0.895 | 0.895 | 0.599 | 0.599 |
| 2 | 0.947 | 0.921 | 0.794 | 0.781 |
| **4** (used by the chain) | **1.000** | **0.936** | **0.925** | **0.849** |



