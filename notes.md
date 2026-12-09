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
