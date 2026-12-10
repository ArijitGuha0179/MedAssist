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

| Retriever (k=4) | hit@4 | MRR | recall@4 | MAP | Misses |
|---|---|---|---|---|---|
| Multi-Query | 1.000 | 0.939 | **0.980** | **0.891** | 0 |
| RAG Fusion | 0.974 | 0.899 | 0.923 | 0.790 | 1 |








