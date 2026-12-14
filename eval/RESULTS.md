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
| Baseline (vector search) | 1.000 | 0.944 | 0.921 | 0.844 | 0 | 0.17 |
| Multi-Query | 1.000 | 0.944 | 0.957 | **0.887** | 0 | 2.17 |
| RAG Fusion | 1.000 | 0.928 | 0.913 | 0.812 | 0 | 3.57 |
| Decomposition | 1.000 | 0.932 | 0.928 | 0.837 | 0 | 2.95 |
| HyDE | 1.000 | 0.936 | **0.961** | 0.873 | 0 | 2.28 |
| Hybrid (BM25 + vector, RRF) | 1.000 | 0.934 | 0.851 | 0.768 | 0 | ~0.2* |
| Hybrid + re-rank (cross-encoder) | 1.000 | 0.915 | 0.899 | 0.798 | 0 | ~0.5* |
| Multi-representation (v4) | 0.977 | **0.965** | 0.899 | 0.861 | 1 (q33) | not timed† |
| Multi-rep + department filter (v4) | 0.977 | **0.965** | 0.899 | 0.862 | 1 (q33) | ~1.8‡ |

\* Hybrid and re-rank were not timed by the eval script; these are rough per-question times from a 4-question smoke test. Neither makes LLM calls.

† Multi-representation makes no LLM calls at question time (the 16 summaries are written once, when the index is built), so it should be about as fast as the baseline. The eval script did not print a time.

‡ Measured by a timed run: 76 s for 43 questions, with no LLM calls. Almost all of it is reloading the MiniLM model for every question (see below).

**Hybrid + re-ranking (v3), run 2026-12-12.** Commands: `python -m eval.eval_retrieval --retriever hybrid` · `--retriever rerank`
- **Hybrid:** BM25 (`BM25Retriever`, lowercase + punctuation-stripping tokenizer) and Chroma each return their top 10, fused with RRF (k=60, chunks matched by source + text), top 4 kept.
- **Re-rank:** hybrid returns up to 20 candidates (top 20 from each), then the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (via LangChain `CrossEncoderReranker`) scores each (question, chunk) pair and keeps the top 4.
- **Result:** on this eval set, hybrid search is *worse* than vector search alone on every ranking metric (recall 0.921 → 0.851, MAP 0.844 → 0.768). Re-ranking recovers part of that (recall 0.899, MAP 0.798) but lowers MRR (0.915) and still does not beat the baseline. The eval questions are mostly paraphrased rather than exact names or numbers, so BM25's keyword matching adds little, and its votes push some vector hits out of the top 4. The cross-encoder was trained on web search (MS MARCO), not hospital FAQs.

**Multi-representation indexing (v4), run 2026-12-14.** Command: `python -m eval.eval_retrieval --retriever multi_rep --k 4`
- **Index** (`retrieval/multi_representation.py`, LangChain `MultiVectorRetriever`): 76 search entries in `chroma_summaries`. Each of the 16 non-FAQ docs is searched on a 2–3 sentence LLM summary (`openai/gpt-oss-120b`) but returns the **whole doc**. Each of the 60 FAQ Q&As is searched and returned as-is. Full docs are kept in `docstore/` (`LocalFileStore`), linked to the summaries by `doc_id`. No department filter is used in this run.
- **Result:** the best MRR so far (0.965) and a high MAP (0.861, behind only Multi-Query and HyDE), but recall@4 (0.899) is below the baseline (0.921), and it is the first retriever with a miss.
- **Miss, q33** ("On which days does Dr. Rahul Bose see patients?"): the neurology summary *does* contain "Dr. Rahul Bose (Mon/Thu, 10–13)", but it ranks 6th. Short FAQ entries about doctors (Q18 migraine, Q16 head of cardiology, Q15 Saturday doctors) are closer to the question. A summary of a whole department is mostly about the department, so one doctor's name in it barely moves the embedding. Questions about **one specific fact** are where a summary is a worse search target than a small chunk.
- **Summary typo:** the radiology summary says "Dr. Farfar Ali" (the doc says Farhan Ali). It does no harm here, because the summary is only used for searching and the LLM gets the full doc. That is one advantage of this design.
- **Context size:** each department hit returns a whole doc (about 1,000–1,800 characters) instead of a 500-character chunk, so the LLM sees more text. Answer quality with this retriever has not been measured yet.

**Department filter (self-query, v4), run 2026-12-14.** Command: `python -m eval.eval_retrieval --retriever multi_rep_filter --k 4`
- **How the department is chosen:** no LLM. `find_department()` (in `retrieval/multi_representation.py`) matches the question against words read from `hospital.db`: the Day 14 `department_keywords` table, the department names, and the doctors' names. If exactly one department matches, it is used. If none or several match, there is no filter.
- **Filter:** `{"$or": [{"department": dept}, {"doc_type": {"$ne": "department"}}]}`. It hides only the *other* departments' docs; policies, services and FAQ entries stay searchable. (A "this department + FAQ" filter would have removed `policy_visitors.md` from q61, "cardiology OPD timings, and is parking free?")
- **Department detection:** right on every department question in the eval set, including q33, from the doctor's name. It returned no department for general questions (fees, parking, ICU visits) and for q65, which mentions two departments.
- **Result:** almost no change from v4 (MAP 0.861 → 0.862; everything else the same). Other departments' docs were rarely in the top 4, so there was little for the filter to remove.
- **q33 still misses, even with the right filter:** the filter removes the radiology summary, so `dept_neurology.md` moves from 6th to 5th. The top 4 are FAQ entries about doctors (Q18, Q16, Q15, Q22), which the filter keeps on purpose. The problem is the search target, not the filter: a whole-department summary is a weak match for a question about one doctor.
- **Speed:** 1.8 s/question because the eval builds a new retriever for each question, and that reloads the embedding model each time (the repeated "Loading weights" lines). Loading the embeddings once would bring it back to milliseconds.

**Multi-part questions only (q61–q65, 2–3 parts each):**

| Retriever (k=4) | hit@4 | MRR | recall@4 | MAP |
|---|---|---|---|---|
| Baseline | 1.000 | 1.000 | 0.883 | 0.811 |
| Multi-Query | 1.000 | 1.000 | 0.883 | 0.832 |
| RAG Fusion | 1.000 | 1.000 | 0.700 | 0.611 |
| Decomposition | 1.000 | 1.000 | **0.950** | **0.878** |
| HyDE | 1.000 | 1.000 | 0.817 | 0.804 |

## Routing (Day 12), run 2026-12-13

Both routers pick one of 5 routes (`info`, `scheduling`, `services`, `emergency`, `medical_advice`) for each of the 65 questions in `queries.json`, scored against `expected_route`.
Commands: `python -m eval.eval_router --router semantic` · `--router logical`

| Router | How it decides | Accuracy | Sec / question | Total (65 q) | Cost |
|---|---|---|---|---|---|
| Semantic | MiniLM embedding, nearest of 47 hand-written examples (none copied from the eval set) | 45/65 = 0.692 | 0.007 | 0.48 s | free, local |
| Logical | LLM (`openai/gpt-oss-120b`, Groq) with structured output (`RouteQuery`) | **56/65 = 0.862** | 1.87 | 121.5 s | 1 LLM call / question |

Runtime counts only the routing call (not router setup).
- **Logical router:** run without `--sleep`, so its time may include waits caused by Groq's free-tier rate limit.
- **Semantic router:** 10/10 emergency and 5/5 medical-advice questions were routed correctly, so its errors are almost all `info` questions (18/35). It matches on topic words rather than on what the patient is asking for: "When can I see my father in the ICU?" went to `services` because of the bed examples, and appointment-policy questions went to `scheduling`.
- **Logical router:** more accurate, but about 250× slower and it uses free-tier quota on every message.
- **Trade-off:** the semantic router is good enough for a fast first safety check; the LLM is needed to tell apart questions about the same topic that ask for different things. This is the design used for the Day 26 safety node: semantic check first, then the LLM.
