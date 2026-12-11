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

### Query translation: Multi-Query and RAG Fusion 
**Setup:** same index and k=4 as the baseline. The LLM (`openai/gpt-oss-120b` on Groq) writes 5 rewrites with a hospital-specific prompt; the original question is also searched (top-4 per query).
- **Multi-Query:** LangChain `MultiQueryRetriever`, unique union of all results.
- **RAG Fusion:** same rewrites, merged with Reciprocal Rank Fusion (k=60).

Commands: `python -m eval.eval_retrieval --retriever multi_query --k 4` · `--retriever rag_fusion`

Results on the 43 scored questions (38 single-part + 5 multi-part), run 2026-12-11. The baseline is re-run on the same 43 questions so every row is comparable.

| Retriever (k=4) | hit@4 | MRR | recall@4 | MAP | Misses | Sec / question |
|---|---|---|---|---|---|---|
| Baseline (vector search) | 1.000 | **0.944** | 0.921 | 0.844 | 0 | 0.17 |
| Multi-Query | 1.000 | **0.944** | 0.957 | **0.887** | 0 | 2.17 |
| RAG Fusion | 1.000 | 0.928 | 0.913 | 0.812 | 0 | 3.57 |
| Decomposition | 1.000 | 0.932 | 0.928 | 0.837 | 0 | 2.95 |
| HyDE | 1.000 | 0.936 | **0.961** | 0.873 | 0 | 2.28 |

**Multi-part questions only (q61–q65, 2–3 parts each):**

| Retriever (k=4) | hit@4 | MRR | recall@4 | MAP |
|---|---|---|---|---|
| Baseline | 1.000 | 1.000 | 0.883 | 0.811 |
| Multi-Query | 1.000 | 1.000 | 0.883 | 0.832 |
| RAG Fusion | 1.000 | 1.000 | 0.700 | 0.611 |
| Decomposition | 1.000 | 1.000 | **0.950** | **0.878** |
| HyDE | 1.000 | 1.000 | 0.817 | 0.804 |








