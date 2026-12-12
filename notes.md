# MediAssist — Study Notes

- [What is the problem with duplicate docs in the knowledge base?](#q-what-is-the-problem-with-duplicate-docs-in-the-knowledge-base)
- [What are the parts of a chunk?](#q-what-are-the-parts-of-a-chunk)
- [Why are we using shutil in ingestion/embed.py?](#q-why-are-we-using-shutil-in-ingestionembedpy)
- [Why do we call the embedding model from config.py?](#q-why-do-we-call-the-embedding-model-from-configpy-get_embeddings)
- [Brief description of the embedding model used](#q-brief-description-of-the-embedding-model-used)
- [Why is adding structured metadata necessary?](#q-why-is-adding-structured-metadata-doc_type-department-necessary)
- [Brief description of LCEL](#q-brief-description-of-lcel-langchain-expression-language)
- [Why are the retriever and the chain in separate folders?](#q-why-are-the-retriever-and-the-chain-in-separate-folders)
- [What are hit@k and MRR?](#q-what-are-hitk-and-mrr-retrieval-metrics-day-6)
- [Why did decomposition and HyDE crash in the eval?](#q-why-did---retriever-decomposition-and---retriever-hyde-crash-in-the-eval)
- [Why was RRF not doing any fusion in hybrid search?](#q-why-was-rrf-not-doing-any-fusion-in-hybrid-search-day-11)
- [Retrieval problems faced and how they were solved](#retrieval-problems-faced-and-how-they-were-solved-days-110)
- [Limitations](#limitations)

---

## Q: What is the problem with duplicate docs in the knowledge base?
*(e.g. loading `HOSPITAL_SPEC.md` together with the 17 docs in `data/docs/`)*

The code still runs fine. The problem shows up at **retrieval time**, because the same facts are stored twice in the vector DB.

**Example:** the ICU visiting hours appear in both `HOSPITAL_SPEC.md` and `visitor_rules.md`. For *"What are ICU visiting hours?"* the top-4 could be:

| # | Chunk | Verdict |
|---|---|---|
| 1 | `visitor_rules.md` (ICU hours) | correct |
| 2 | `HOSPITAL_SPEC.md` (ICU hours again) | duplicate, adds nothing |
| 3 | `HOSPITAL_SPEC.md` (general timings) | summary, no details |
| 4 | `visitor_rules.md` (visitor pass rules) | |

**Three problems:**
1. **Wasted top-k slots:** duplicates push useful chunks (extra details) below the top-k cutoff, so the LLM never sees them. Precision@k drops.
2. **Messy chunks:** the spec is mostly tables. The splitter cuts tables mid-way, so chunks lose their header row and the LLM can't tell what each column means.
3. **Confusing eval:** if the eval says the correct source is `visitor_rules.md` but the spec chunk comes first, hit@k and MRR count it as WRONG, even though the content is right. Citations also point to the wrong file.

**Rule:** index only what the "hospital publishes" (`data/docs/`).
- The spec is my build notes, so keep it out of the vector DB.
- Structured tables (doctor schedules) go into SQLite for the tools.
- Fix in `ingestion/load.py`: load only `data/docs/`.

---

## Q: What are the parts of a chunk?

A chunk is just a LangChain `Document` (a small piece of a bigger doc). It has 2 parts in Python, and gets 2 more once stored in the vector DB.

1. **`page_content`**: the actual text of the chunk (what gets embedded and what the LLM reads).
2. **`metadata`**: a dict of extra info *about* the chunk, e.g.
   - `source`: file it came from (set by the loader, copied to every chunk by the splitter)
   - `start_index`: character position in the original doc (only if the splitter uses `add_start_index=True`)
   - `page`: page number (PDF loaders)

   Used for citations, filtering (e.g. only dept docs), and the eval's `source_doc` check.

**After storing in Chroma:**

3. **`id`**: unique ID of the chunk in the vector DB.
4. **`embedding`**: the vector (384 numbers for all-MiniLM-L6-v2) made by the bi-encoder from `page_content`. Used for similarity search.

**Example:**
```python
Document(
    page_content="ICU visiting hours: 12:00-12:30 and 18:00-18:30, one visitor at a time...",
    metadata={"source": "data/docs/visitor_rules.md", "start_index": 412},
)
```

**How chunks are made (splitter settings):**
- `chunk_size`: max length of `page_content` (in characters by default)
- `chunk_overlap`: characters repeated between neighbouring chunks so a sentence cut at the border isn't lost

---

## Q: Why are we using shutil in ingestion/embed.py?

`shutil` is Python's built-in module for file/folder operations. `shutil.rmtree(CHROMA_DIR, ignore_errors=True)` deletes the whole old Chroma folder (`chroma_db/`) before building the index again.

**Why:** `Chroma.from_documents(..., persist_directory=CHROMA_DIR)` **adds** chunks to whatever is already saved there. Without deleting first, every run of `embed.py` would add the same chunks again, so the DB fills with duplicates (same problem as the duplicate-docs note: wasted top-k slots, wrong metrics).

- `ignore_errors=True`: no crash on the very first run, when the folder doesn't exist yet.
- **Result:** every run builds a fresh, clean index from `data/docs/`.

---

## Q: Why do we call the embedding model from config.py (get_embeddings())?

`config.py` is the **one** place that creates shared models (the LLM and the embedding model). Everything else imports from there.

**Why it matters for embeddings specifically:**
1. **Same model for indexing AND querying.** The chunks are embedded in `embed.py`; later the retriever embeds the user's question. Both MUST use the same model, otherwise the vectors live in different "spaces" and similarity search returns garbage. One shared function guarantees this.
2. **One-line change.** To try a different embedding model, edit `EMBEDDING_MODEL` in `config.py` only (then rebuild the index).
3. **No repeated code:** load model name + settings once, reuse everywhere.

> Note: `embed.py` also has `from langchain_huggingface import HuggingFaceEmbeddings` (line 4) but never uses it, since `get_embeddings()` already does that. That import can be removed.

---

## Q: Brief description of the embedding model used

**`sentence-transformers/all-MiniLM-L6-v2`**

| | |
|---|---|
| **What it is** | A small **bi-encoder** (sentence-transformers). It turns a piece of text into ONE vector that captures its meaning. |
| **Size** | ~22M parameters, ~90 MB; runs fine on CPU (no GPU needed). |
| **Architecture** | MiniLM, 6 transformer **encoder** layers (a distilled, smaller BERT-style model). Token vectors are mean-pooled into one sentence vector. |
| **Output** | 384-dimensional vector per text (normalized; compare with cosine similarity). |
| **Max input** | 256 word-pieces (tokens); longer text is **cut off**. Keep `chunk_size` well under this (~1000 characters is already around the limit), or the end of a chunk is ignored when embedding. |
| **Trained on** | ~1 billion sentence pairs (question-answer, similar sentences) with contrastive learning, so similar meanings get close vectors. |
| **Cost** | Free, runs locally via `langchain-huggingface` (`HuggingFaceEmbeddings`), no API key. |
| **Trade-off** | Fast and light, but less accurate than bigger models (e.g. bge-base / bge-large). Good enough for MediAssist; a cross-encoder re-ranker can fix precision later. |

---

## Q: Why is adding structured metadata (doc_type, department) necessary?

Not strictly necessary today: RAG works without it. It fixes problems that **pure semantic search** has as the project grows.

**The problem:** all 10 `dept_*.md` files use the same template (Location, Head of Department, OPD timings, Services), so their chunks look VERY similar to the embedding model:
```
"Head of Department: Dr. Arindam Sen"  (Cardiology)
"Head of Department: Dr. Rahul Bose"   (Neurology)
```
Question: *"Who heads the heart department?"* The embedding must link "heart" to "Cardiology". It often works, but not reliably. Neurology's chunk may land in the top 3 and the LLM answers with the WRONG doctor.

**With metadata the search CANNOT return other departments:**
```python
similarity_search("Who is the head of department?",
                  filter={"department": "Cardiology"})
```
Semantic search **guesses** by similarity; a filter **guarantees** the right group. Both together = filter precision + meaning-based flexibility.

**Where it is needed in the plan:**
- **Routing (Days 7–8):** router picks "Cardiology", the filter acts on it.
- **Agents:** Info agent filters `doc_type="policy"`, Scheduling agent filters department docs.
- **Citations:** "Source: dept_cardiology.md" instead of a full path.
- **Eval (Day 6):** scores per `doc_type` show WHERE retrieval is weak.

> Note: metadata is structured labels (exact match, like the label on a book's spine); `page_content` is unstructured text (searched by meaning). Labels must be added in `load_docs()` BEFORE indexing (chunks inherit them), then rebuild the index.

---

## Q: Brief description of LCEL (LangChain Expression Language)

LCEL is a way to connect pipeline steps with the `|` (pipe) operator, like a Unix pipe: the **output** of each step becomes the **input** of the next.
```python
chain = step1 | step2 | step3
chain.invoke(x)   # == step3(step2(step1(x)))
```

**Key idea:** every component is a **Runnable** (retriever, prompt, LLM, output parser, and the whole chain itself). All Runnables share:

| Method | Does |
|---|---|
| `.invoke(x)` | run on one input |
| `.batch([x1, x2])` | run on many inputs in parallel |
| `.stream(x)` | stream the output token by token |

Old methods (`get_relevant_documents`, `run`, `predict`) are removed; always use `.invoke()`.

**Building blocks in `rag/chain.py`:**

| Block | Input → Output |
|---|---|
| `retriever` | question (str) → list of 4 Documents |
| `format_docs` | list of Documents → one context string (plain function, auto-wrapped as `RunnableLambda`) |
| `{"context": ..., "question": ...}` | a dict = `RunnableParallel`; runs EACH value on the SAME input and builds a dict |
| `RunnablePassthrough()` | returns its input unchanged (keeps the question so it can fill `{question}`) |
| `ChatPromptTemplate` | dict → prompt messages |
| `get_llm()` | prompt → `AIMessage` |
| `StrOutputParser()` | `AIMessage` → plain string answer |

**The v1 chain:**
```python
{"context": retriever | format_docs, "question": RunnablePassthrough()}
| prompt | get_llm() | StrOutputParser()
```

**Flow:** "ICU visiting hours?" → {context, question} → prompt → LLM → AIMessage → "12:00-12:30 and 18:00-18:30 (Source: ...)"

**Rule:** the dict keys must match the prompt's `{variables}`.

---

## Q: Why are the retriever and the chain in separate folders?
*(`retrieval/basic.py` vs `rag/chain.py`)*

Each folder does ONE job:

| File | Job |
|---|---|
| `retrieval/basic.py` | `get_retriever()`: **search only** (question → top-k chunks; MiniLM + Chroma, no LLM) |
| `rag/chain.py` | `build_rag_chain()`: **generation** (prompt + LLM + parser, uses `get_retriever()`) |
| `chat.py` | CLI loop that calls the chain |

**Why split them:**
1. **Easy to swap retrievers.** Days 9–12 add RAG Fusion, hybrid (BM25 + vectors) and re-ranking as new files in `retrieval/`. The chain stays the same; only the retriever it gets changes.
2. **Retrieval can be evaluated alone.** hit@k and MRR (Day 6) only need the retriever: fast, and no Groq calls or quota used.
3. **Reuse in agents.** The Info agent later uses the same retriever as a TOOL with its own prompt.
4. **Matches RAG itself:** R (retrieval) and G (generation) are separate steps, so they live in separate modules.

---

## Q: What are hit@k and MRR? (retrieval metrics, Day 6)
*(CME295 L6 "Quantify performance of retrieval"; CS224N L11 reference-based evaluation)*

**The setup.** For every eval question I already know which file(s) contain the answer (the **label**, e.g. `relevant_docs: ["policy_visitors.md", "faq.md"]`). I run the retriever, get the top-k chunks **in rank order**, and look at which file each chunk came from.

**Analogy: a Google results page.**
- **hit@k** asks: *is a correct link anywhere on the first page (top k)?* Yes or no.
- **MRR** asks: *how far down did I have to scroll to the first correct link?* Position 1 is best.

### hit@k: "Did the right doc make it into the top k?"
Per question: **1** if at least one relevant file is in the top k, else **0**. Then average over all questions.

```
hit@k = (questions with a relevant chunk in the top k) / (total questions)
```

**Why it matters most for RAG:** the chain sends exactly the top k=4 chunks to the LLM. If the right chunk is not in the top 4, the LLM **cannot** answer correctly, however smart it is. So hit@4 is the ceiling on how many questions the whole system can answer.

### MRR (Mean Reciprocal Rank): "How high was the first right doc?"
Per question: **RR = 1 / (rank of the FIRST relevant chunk)**, or **0** if none is in the top k. Then average.

| First relevant chunk at rank | 1 | 2 | 3 | 4 | not in top k |
|---|---|---|---|---|---|
| RR | 1.0 | 0.5 | 0.33 | 0.25 | 0 |

The score drops fast: rank 1 vs rank 2 halves it. So MRR rewards putting the right chunk **at the very top**. That matters because LLMs pay most attention to the start of the context ("lost in the middle"), and it is what re-ranking (cross-encoder) is meant to improve.

### Worked example (k = 4, 3 questions)

| Question | Relevant | Top-4 retrieved (rank 1 → 4) | First hit at | hit@4 | RR |
|---|---|---|---|---|---|
| Q1 ICU visiting hours? | policy_visitors.md, faq.md | **faq.md**, policy_visitors.md, dept_cardiology.md, faq.md | 1 | 1 | 1.0 |
| Q2 Who heads Cardiology? | dept_cardiology.md | faq.md, **dept_cardiology.md**, ... | 2 | 1 | 0.5 |
| Q3 Is parking free? | faq.md | dept_ent.md, policy_admission.md, service_pharmacy.md, dept_radiology.md | none | 0 | 0 |

```
hit@4 = (1 + 1 + 0) / 3 = 0.67   → 67% of questions had the answer somewhere in the top 4
MRR   = (1.0 + 0.5 + 0) / 3 = 0.50
```

### hit@k vs MRR: why report both

| | hit@k | MRR |
|---|---|---|
| Question it answers | Is it **there**? | Is it **near the top**? |
| Cares about order? | No (rank 1 and rank 4 count the same) | Yes |
| Counts more than one relevant chunk? | No, one is enough | No, only the FIRST one |
| Improved most by | Better recall: multi-query, RAG Fusion, hybrid BM25 | Better ranking: cross-encoder re-ranking |

Two retrievers can have the **same hit@4 but different MRR**: both find the right doc, but one puts it at rank 1 and the other at rank 4. MRR shows the difference.

### Important points
- **No semantics inside the metric.** hit@k and MRR only compare **file names and ranks** to my labels (pure counting, no model). The meaning-matching happens in the **retriever** (MiniLM embeddings + cosine similarity), which is what is being tested. So they are free, instant and deterministic: the same number every run, which is what an ablation table needs.
- **Labels must list ALL correct files.** A chunk with the right content from a file that is not in the label counts as a **miss** (e.g. `faq.md` repeats many facts). Hence `relevant_docs` is a list, and any one of them counts as a hit.
- **hit@k vs Recall@k:** hit@k = "found at least one" (yes/no). Recall@k = "found what fraction of all relevant chunks".
- **Always state k.** hit@1, hit@4 and hit@10 are different numbers. Use the k the chain actually uses (4).
- **Write questions in patient language**, not copied from the docs ("When can I see my dad in the ICU?", not "ICU visiting hours"), or the scores will be too optimistic (the lexical overlap bias from CS224N L11).
- **Why not an LLM judge here?** I already have exact labels (I wrote the docs), so labels are exact, free and stable. An LLM judge is for when there are no labels, or for judging the **answer** (RAGAS faithfulness, Day 29).

### Code sketch (`eval/eval_retrieval.py`)
```python
def evaluate(retriever, queries, k=4):
    hits, rrs = [], []
    for q in queries:
        files = [d.metadata["file"] for d in retriever.invoke(q["question"])[:k]]
        relevant = set(q["relevant_docs"])
        rank = next((i + 1 for i, f in enumerate(files) if f in relevant), None)
        hits.append(1 if rank else 0)
        rrs.append(1 / rank if rank else 0)
    return {"hit@k": sum(hits) / len(hits), "MRR": sum(rrs) / len(rrs)}
```

---

## Q: Why did `--retriever decomposition` and `--retriever hyde` crash in the eval?
*(Both gave `AttributeError: 'function' object has no attribute 'invoke'`)*

**Rule:** `evaluate()` calls `retriever.invoke(question)`. Whatever I pass as `retriever` must be a **Runnable** (an object with `.invoke()`), like a Chroma retriever, a `MultiQueryRetriever` or an LCEL chain. A plain Python function has no `.invoke()`.

**1. Decomposition: passed a plain function**
```python
retriever = answer_with_decomposition                                   # ❌ plain function
retriever = RunnableLambda(lambda q: answer_with_decomposition(q, k))   # ✅ wrapped
```
`RunnableLambda` wraps a normal function so it gets `.invoke()`: `.invoke(q)` just calls the function with `q`. Same trick as for RAG Fusion.

**2. HyDE: passed the factory instead of calling it**
```python
retriever = get_hyde_retriever        # ❌ the function that BUILDS a retriever
retriever = get_hyde_retriever(k)     # ✅ call it → returns a chain (prompt | llm | parser | retriever)
```
`get_hyde_retriever` is a **factory**: calling it builds and returns the retriever. Without the `()`, I passed the factory itself (a function), which has no `.invoke()`.

**How to tell them apart:**

| I have | Has `.invoke()`? | What to do |
|---|---|---|
| A retriever or LCEL chain (`get_retriever(k)`, `get_hyde_retriever(k)`) | ✅ | Pass it directly |
| A factory (`get_hyde_retriever`, no `()`) | ❌ | Call it: add `(k)` |
| A plain function taking a question (`rag_fusion_search`, `answer_with_decomposition`) | ❌ | Wrap it: `RunnableLambda(lambda q: f(q, ...))` |

**Takeaway:** a function name without `()` is the function itself, not its result. And anything going into `evaluate()` or an LCEL `|` pipe must be a Runnable.

---

## Q: Why was RRF not doing any fusion in hybrid search? (Day 11)

**Fusion is supposed to work like this:** if **both** BM25 and dense search find the same chunk, its RRF scores **add up**, so it beats chunks that only one retriever found:
```
MRI chunk: BM25 rank 0  → 1/60 = 0.0167
           dense rank 2 → 1/62 = 0.0161
           total             = 0.0328   ← should be #1
```

**What actually happened:** RRF keeps scores in a dictionary, and it used **`dumps(doc)` as the key** to decide "have I seen this chunk already?". `dumps` turns the **whole** `Document` into a string, including its **`id`**.

The same MRI chunk came back from the two retrievers with different ids:

| From | text | id |
|---|---|---|
| Chroma | "MRI scan: free…" | `b3b915c4-…` (Chroma assigns one when it stores the chunk) |
| BM25 | "MRI scan: free…" | `None` (BM25 is built from `split_docs()` chunks, which never got an id) |

The text was the same, but the ids were different, so the two `dumps()` strings were different. The dictionary got **2 separate entries**:
```
key_A (Chroma copy) → 0.0161
key_B (BM25 copy)   → 0.0167
```
The scores never added up. The output was just both lists interleaved by rank, with **duplicate chunks**, and agreement counted for nothing. Agreement is the whole point of hybrid search.
**Proof from the test** on "What does an MRI cost?": 1 chunk with the same text appeared in both lists, and 0 of them shared a `dumps()` key.

**Why RAG Fusion never showed it:** there, **every** list came from Chroma, so the same chunk always had the same `id` and `dumps()` matched. The bug only appears when the lists come from **different retrievers**.

**Fix:** identify a chunk by **what it is** (its file and its text), not by the object's id:
```python
def reciprocal_rank_fusion(results, k=60):
    fused_scores, docs_by_key = {}, {}
    for docs in results:
        for rank, doc in enumerate(docs):
            key = (doc.metadata.get("source"), doc.page_content)   # same chunk → same key
            docs_by_key[key] = doc                                 # keep one real Document per key
            fused_scores[key] = fused_scores.get(key, 0) + 1 / (rank + k)
    return [docs_by_key[key] for key in sorted(fused_scores, key=fused_scores.get, reverse=True)]
```
- `source` is part of the key so that two different files with identical text stay separate.
- A tuple can be a dictionary key because it can't be changed after it's created.
- `docs_by_key` means you return real Documents, so `dumps`/`loads` aren't needed.

**Related mistake:** don't call `reciprocal_rank_fusion(..., k=4)` to get the top 4. RRF's `k` is the **smoothing constant (60)**. Passing 4 makes the #1 result of either list dominate. Keep 60 and slice afterwards: `reciprocal_rank_fusion([...])[:4]`.

**Takeaway:** RRF assumes it can recognise *the same chunk* across lists. If the key includes anything that differs between retrievers (ids, scores, extra metadata), fusion silently turns into concatenation. Nothing crashes, and only the eval shows it.

---

## Retrieval problems faced and how they were solved (Days 1–10)

✅ = solved · ⚠️ = partly solved / worked around · ❌ = still open

### Knowledge base and indexing
1. ✅ **Duplicate facts in the index.** `HOSPITAL_SPEC.md` was loaded together with the 17 docs, so the same facts appeared twice and wasted top-k slots.
   **Fix:** index only `data/docs/`; the spec is build notes, not a published document.
2. ✅ **Every chunk stored twice (150 vectors instead of 75).** `Chroma.from_documents` appends to an existing DB, so each run of `embed.py` added another copy.
   **Fix:** `shutil.rmtree(CHROMA_DIR)` before every rebuild, so each build starts from an empty index.
3. ✅ **Index out of date after code changes.** Metadata added in `load.py` did not appear in Chroma because the old index was still on disk.
   **Fix:** rule: after any change to the docs, `load.py` or `split.py`, rebuild with `python -m ingestion.embed`.
4. ✅ **Chunks cut in the middle of sections.** The default splitter breaks on blank lines only.
   **Fix:** `RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN)` splits at headings first (59 instead of 51 chunks start at a heading).
5. ✅ **Embedding model defined in two places.** Index-time and query-time embeddings could drift apart.
   **Fix:** a single `get_embeddings()` in `config.py`, used by both `embed.py` and the retriever.
6. ✅ **Department metadata didn't match the spec** (`Ent`, `Emergency Trauma`, `Gynecology Obstetrics`), so filters would fail.
   **Fix:** names fixed in `load.py` to match `HOSPITAL_SPEC.md` (`ENT`, `Emergency & Trauma`, `Gynecology & Obstetrics`).
7. ✅ **Citations showed a long absolute path.**
   **Fix:** added a `file` metadata field (e.g. `policy_visitors.md`) used for citations and eval.
8. ✅ **Empty results when run from another folder.** `CHROMA_DIR` is a relative path, so a different working directory opened a new empty DB.
   **Fix:** always run from the project root with `python -m ...`.

### Evaluation
9. ✅ **One correct file per question was too strict.** `faq.md` repeats many facts, so correct FAQ chunks were counted as misses.
   **Fix:** `relevant_files` is a list; a hit counts if any listed file is retrieved.
10. ✅ **Repeated chunks from the same file inflated scores.**
    **Fix:** `relevant_flags()` counts a file as relevant only the first time it appears in the ranking.
11. ⚠️ **Scores are optimistic.** I wrote the questions with the docs open (lexical-overlap bias, CS224N L11), and hit@4 is already 1.000 for every method.
    **Workaround:** questions written in patient language; compare on MRR / recall / MAP instead of hit@4. More, harder questions are still needed.
12. ⚠️ **Results change between runs.** LLM rewrites are not fully deterministic even at temperature 0 (Multi-Query recall 0.980 vs 0.967 on two runs; RAG Fusion missed q25 once, not the next time).
    **Workaround:** treat differences of ~0.01–0.02 as noise; average several runs before drawing conclusions.

### Ranking quality
13. ⚠️ **`faq.md` dominates the top results.** Short Q&A chunks match patient questions well and push the department/policy docs down (without FAQ labels: hit@4 0.897, MRR 0.687).
    **Status:** accepted for now (the FAQ answers are correct); hybrid search + re-ranking (Phase 2) should help.
14. ❌ **Some correct chunks rank low** (q25 "MRI cost" at rank 4; q17 discharge documents got admission chunks first).
    **Plan:** BM25 hybrid search (exact word "MRI") and cross-encoder re-ranking.
15. ❌ **Plain top-k retrieval can't prove that something doesn't exist** ("Do you have Oncology?" → "I don't know").
    **Plan:** overview doc listing all departments, better prompt, SQL tools for list questions.

### Query translation (Days 7–10)
16. ✅ **`MultiQueryRetriever` dropped the original question** (`include_original=False` by default).
    **Fix:** `include_original=True`, so the user's own wording is always searched.
17. ⚠️ **Multi-Query output is not ranked.** It returns a unique union in the order found, so MRR/MAP are not meaningful for it.
    **Fix:** implemented RAG Fusion (RRF) for a real ranking; for Multi-Query, compare hit/recall.
18. ✅ **RRF code from the tutorial didn't run** (`langchain.load` no longer exists) **and returned `(doc, score)` tuples.**
    **Fix:** `from langchain_core.load import dumps, loads`; return only the documents.
19. ⚠️ **RAG Fusion hurt multi-part questions** (recall 0.700 vs 0.883 baseline). RRF rewards chunks that many rewrites agree on, so the second part of a question gets pushed out.
    **Fix:** use Decomposition for multi-part questions (recall 0.950); RAG Fusion is not the default.
20. ✅ **Sub-questions competed for the same top-k slots.**
    **Fix:** `interleave()` (round-robin) instead of RRF, so every sub-question gets at least one chunk.
21. ✅ **Step-back prompting was getting complicated for little gain.** Docs are short factual pages, so a "more general" question adds little.
    **Fix:** dropped step-back and documented why.
22. ⚠️ **HyDE writes made-up facts** (e.g. prices, although everything is free), which can pull the search towards wrong chunks.
    **Status:** safe because the fake passage is only used for search; prompt should name the hospital and say services are free.
23. ✅ **Eval crashed for Decomposition and HyDE** (a plain function has no `.invoke()`; the HyDE factory was passed without calling it).
    **Fix:** `RunnableLambda(lambda q: ...)` for decomposition; `get_hyde_retriever(k)` for HyDE.
24. ⚠️ **Query translation is slow.** One extra LLM call per question: 2–3.5 s vs 0.17 s for the baseline.
    **Status:** use it only where it helps (e.g. Decomposition for multi-part questions, chosen by a router later).

---

## Limitations

### 1. Can't say something does NOT exist (e.g. a missing department) — **To be Fixed**

**Problem:** for *"Do you have an Oncology department?"* the v1 chain answers **"I don't know"**. That's safe (it doesn't invent a department), but a real help desk would say *"No, we don't have Oncology. Our departments are Cardiology, Orthopedics, …"*

**Why it happens:**
- Retrieval **always returns k chunks**, even when none are relevant. For "Oncology", Chroma returns the 4 *nearest* chunks (e.g. Radiology, General Medicine). The LLM sees nothing about oncology and, because the prompt says "answer only from context", says "I don't know".
- **Top-k retrieval can't prove absence.** To say "we don't have X", the model needs the **complete list** of what exists. The knowledge is spread over 10 separate `dept_*.md` files, so no single chunk says "these are ALL our departments".

**Three kinds of "I don't know":**

| Case | Example | Is "I don't know" right? |
|---|---|---|
| 1. Truly not in the docs | "Do you have a swimming pool?" | ✅ Correct |
| 2. Doesn't exist, and the docs *could* prove it | "Is there an Oncology dept?" | ⚠️ Safe, but should say "No, we have these 10…" |
| 3. In the docs, but retrieval missed it | Question worded very differently from the doc | ❌ Retrieval failure (the dangerous one) |

**Planned fixes:**
1. **Overview doc (quick fix):** add `hospital_overview.md` listing all 10 departments, key numbers and timings, so "Oncology?" retrieves the full list.
2. **Better prompt:** "If the context lists all departments/services and the item isn't among them, say we don't offer it and list what we do offer."
3. **Query rewriting (Days 7–10):** multi-query / HyDE reduce case 3 by searching with several wordings.
4. **Agentic RAG (CRAG / Self-RAG, Days 11+):** a grader checks whether retrieved chunks are relevant; if not, rewrite the query and retry.
5. **SQL tools:** "which departments exist?" / "which doctors are free on Saturday?" are list/count questions, answered exactly by a database (`SELECT name FROM departments`), never reliably by top-4 chunks.
6. **Eval (Day 6):** add "Oncology department?"-style questions to the eval set as **"should say not available"** cases.

**Takeaway:** plain RAG is good at *"what does the doc say about X?"* but weak at *"does X exist?"* and *"list all X"*. That's why the later phases add grading, retries and tools.
