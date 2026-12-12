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
| Hybrid (BM25 + vector, RRF) | 1.000 | 0.934 | 0.851 | 0.768 | 0 | ~0.2* |
| Hybrid + re-rank (cross-encoder) | 1.000 | 0.915 | 0.899 | 0.798 | 0 | ~0.5* |

\* Hybrid and re-rank were not timed by the eval script; these are rough per-question times from a 4-question smoke test. Neither makes LLM calls.

**Hybrid + re-ranking (v3), run 2026-12-12.** Commands: `python -m eval.eval_retrieval --retriever hybrid` · `--retriever rerank`
- **Hybrid:** BM25 (`BM25Retriever`, lowercase + punctuation-stripping tokenizer) and Chroma each return their top 10, fused with RRF (k=60, chunks matched by source + text), top 4 kept.
- **Re-rank:** hybrid returns up to 20 candidates (top 20 from each), then the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (via LangChain `CrossEncoderReranker`) scores each (question, chunk) pair and keeps the top 4.
- **Result:** on this eval set, hybrid search is *worse* than vector search alone on every ranking metric (recall 0.921 → 0.851, MAP 0.844 → 0.768). Re-ranking recovers part of that (recall 0.899, MAP 0.798) but lowers MRR (0.915) and still does not beat the baseline. The eval questions are mostly paraphrased rather than exact names or numbers, so BM25's keyword matching adds little, and its votes push some vector hits out of the top 4. The cross-encoder was trained on web search (MS MARCO), not hospital FAQs.

**Multi-part questions only (q61–q65, 2–3 parts each):**

| Retriever (k=4) | hit@4 | MRR | recall@4 | MAP |
|---|---|---|---|---|
| Baseline | 1.000 | 1.000 | 0.883 | 0.811 |
| Multi-Query | 1.000 | 1.000 | 0.883 | 0.832 |
| RAG Fusion | 1.000 | 1.000 | 0.700 | 0.611 |
| Decomposition | 1.000 | 1.000 | **0.950** | **0.878** |
| HyDE | 1.000 | 1.000 | 0.817 | 0.804 |








