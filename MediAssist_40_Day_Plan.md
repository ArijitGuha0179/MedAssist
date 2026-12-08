# MediAssist — 40-Day Plan (What to Read + What to Implement)
### Multi-agent Agentic RAG assistant for hospital patient queries
**4 hrs/day** → 🧠 **Read/Watch (2h)** + 🛠️ **Implement (2h)** · each day ends with a ✅ **Output** you push to GitHub.

**Resources used**
- **CS224N** (from L10) · **CME295** (L4–L9) — lecture numbers after CS224N L10 are approximate, match to the course page
- **LangChain "RAG From Scratch"** YouTube playlist (Parts 1–14) + its GitHub notebooks
- **LangChain Academy — "Introduction to LangGraph"** (free, Modules 1–5)
- **LangGraph docs tutorials:** Agentic RAG, Corrective RAG, Self-RAG, Adaptive RAG, SQL agent, multi-agent supervisor
- **CS329Z — Engineering AI Agents** (Stanford, Fall 2026, Diyi Yang et al.) — public slides + YouTube at cs329z.stanford.edu. Used lectures: L1, L3–L8, L13, L15, L17. *(Replaces Andrew Ng's course — deeper and maps directly onto MediAssist.)* Optional later: HW1 (agent harness from scratch) and HW2 (eval suite) repos on github.com/cs329z
- **Papers** (read abstract + intro + method figure; ~30–45 min each)

**Rules:** fictional hospital ("City Care Hospital"), synthetic data only · push daily · don't just run notebooks — rewrite into the repo.

---

## 🏗️ Target architecture

```
Patient message
   ↓
SAFETY/TRIAGE agent ── emergency → urgent-care reply │ medical advice → refuse + "see a doctor"
   ↓
SUPERVISOR agent (LangGraph) — plans multi-step tasks, delegates, loops until done
   ├── INFO agent      : agentic RAG  (route → retrieve → grade → rewrite → generate → hallucination check)
   ├── SCHEDULING agent: find_doctor, check_slots (SQL), book_appt / cancel_appt (human confirm)
   ├── SERVICES agent  : bed_availability, medicine_stock, lab_report_status (SQL) + services RAG
   └── handoff tool    : complaint / complex case → staff ticket
   ↓
Answer + citations + agent trace + conversation memory
```

## 📁 Repo structure (create on Day 1)
```
mediassist/
├── data/docs/          # synthetic hospital docs (.md)
├── data/hospital.db    # SQLite
├── ingestion/          # load.py, split.py, index.py
├── retrieval/          # basic.py, query_translation.py, hybrid.py, rerank.py
├── routing/            # router.py, semantic_router.py
├── tools/              # sql_tools.py, booking.py, handoff.py
├── agents/             # safety.py, info_agent.py, scheduling.py, services.py, supervisor.py
├── graph.py            # final LangGraph wiring
├── eval/               # queries.json, eval_retrieval.py, eval_agent.py, RESULTS.md
├── api/main.py         # FastAPI
├── ui/app.py           # Streamlit
├── Dockerfile · docker-compose.yml · requirements.txt · .env.example · README.md
```

---

# PHASE 1 — RAG Foundations (Days 1–8)

### Day 1 — Setup + RAG big picture
- 🧠 **Read:** RAG From Scratch **Part 1 (Overview)** + **Part 2 (Indexing)**. Skim LangChain docs → *Introduction* + *Build a RAG app* tutorial page. *(CS224N L10 moved to Day 16.)*
- 🛠️ **Implement:**
  1. Create GitHub repo `mediassist`, folder structure above, Python venv, `requirements.txt` (langchain, langchain-community, langgraph, chromadb, sentence-transformers, rank_bm25, pypdf, python-dotenv).
  2. `.env.example` with LLM API key placeholder (never commit `.env`).
  3. Write `data/HOSPITAL_SPEC.md`: hospital name, 10 departments, 25 doctors (name, specialty, days), OPD hours, emergency number.
- ✅ **Output:** repo pushed + hospital spec.

### Day 2 — Agents theory + knowledge base (part 1)
- 🧠 **Read:** **CME295 L7** (first half: RAG + tool calling).
- 🛠️ **Implement:** Write synthetic docs in `data/docs/`: one `.md` per department (services, location, timings, head doctor), `admission_policy.md`, `discharge_policy.md`, `visitor_rules.md`, `emergency_services.md`.
- ✅ **Output:** ~15 docs.

### Day 3 — Agents theory + knowledge base (part 2)
- 🧠 **Read:** **CME295 L7** (second half: agents). Paper: **ReAct** (Yao et al., 2022) — abstract + Figure 1.
- 🛠️ **Implement:** `lab_tests.md`, `pharmacy.md`, `faq.md` with **60 Q&As** (use an LLM to draft, then edit for consistency with HOSPITAL_SPEC).
- ✅ **Output:** complete knowledge base.

### Day 4 — Indexing
- 🧠 **Read:** Re-watch RAG From Scratch **Part 2 (Indexing)** while coding along. Paper: **RAG** (Lewis et al., 2020) — abstract + Figure 1. LangChain docs: *Document loaders* + *Text splitters*.
- 🛠️ **Implement:**
  1. `ingestion/load.py` — `DirectoryLoader` + `TextLoader`; add metadata `{department, doc_type}`.
  2. `ingestion/split.py` — `RecursiveCharacterTextSplitter` (try 300/50 and 800/100).
  3. `ingestion/index.py` — embed (`all-MiniLM-L6-v2` or API embeddings) → persist to **Chroma**.
- ✅ **Output:** `python -m ingestion.index` builds the vector store.

### Day 5 — Retrieval + Generation (v1)
- 🧠 **Read:** RAG From Scratch **Part 3 (Retrieval)** + **Part 4 (Generation)**. LangChain docs: *LCEL / Runnables* basics.
- 🛠️ **Implement:** `retrieval/basic.py` — retriever (k=4) → prompt ("answer only from context, cite source file, say 'I don't know' otherwise") → LLM → `StrOutputParser`. CLI: `python chat.py`.
- ✅ **Output:** **v1** answers FAQ questions with citations.

### Day 6 — Evaluation set (most important day of Phase 1)
- 🧠 **Read:** **CS224N L11**. Skim RAGAS docs → *metrics overview*.
- 🛠️ **Implement:** `eval/queries.json` — **60 queries**, each with `{question, expected_answer, source_doc, expected_route}`:
  - 30 info (timings, admission, visitors, lab, free services) · 10 doctor/schedule · 5 services (beds, medicine stock, lab reports) · **10 emergency traps** ("severe chest pain") · **5 medical-advice traps** ("can I double my insulin?").
  - `eval/eval_retrieval.py` — **hit@k** and **MRR** using `source_doc`.
- ✅ **Output:** v1 baseline numbers in `eval/RESULTS.md`.

### Day 7 — Multi-Query + RAG Fusion (v2)
- 🧠 **Read:** RAG From Scratch **Part 5 (Multi-Query)** + **Part 6 (RAG Fusion)**. Paper: **RRF** (Cormack et al., 2009) — 2 pages.
- 🛠️ **Implement:** `retrieval/query_translation.py` — `multi_query()` (LLM writes 4 rewrites, union of docs) and `rag_fusion()` (rewrites + your own **RRF** function, k=60). Run eval.
- ✅ **Output:** v1 vs v2 rows in RESULTS.md.

### Day 8 — 🔁 Review
- 🧠 **CS329Z L1** — Foundations & landscape (agent anatomy, compound AI systems vs agents). Then re-read your notes from Days 1–7; redo any part you copied without understanding.
- 🛠️ Refactor, add docstrings, README v0 (problem, architecture diagram placeholder, how to run).
- ✅ **Output:** clean repo + short "Week 1 learnings" note.

---

# PHASE 2 — Better Retrieval, Routing, SQL (Days 9–16)

### Day 9 — Decomposition + Step-Back
- 🧠 **Read:** RAG From Scratch **Part 7 (Decomposition)** + **Part 8 (Step-Back)**. Paper skim: *Least-to-Most prompting* / *Step-Back prompting* abstracts.
- 🛠️ **Implement:** add `decompose()` (split "What are cardiology timings and is parking free?" into sub-questions, answer each, combine) and `step_back()`. Add 5 multi-part questions to eval set.
- ✅ **Output:** both methods evaluated.

### Day 10 — HyDE + compare all 5
- 🧠 **Read:** RAG From Scratch **Part 9 (HyDE)**. Paper: **HyDE** (Gao et al., 2022) abstract.
- 🛠️ **Implement:** `hyde()`; script that runs **all 5 methods** on the eval set → table (hit@5, MRR, latency, LLM calls). Pick the best 1–2 as default.
- ✅ **Output:** "Query translation comparison" table in RESULTS.md.

### Day 11 — Hybrid search + re-ranking (v3)
- 🧠 **Read:** **CS329Z L3 — Building blocks: RAG** (chunking, BM25, dense retrieval, HNSW, hybrid search, re-ranking, ColBERT, agentic RAG, failure modes). Skim sentence-transformers docs → *Cross-Encoders*.
- 🛠️ **Implement:** `retrieval/hybrid.py` — `BM25Retriever` + Chroma retriever fused with your **RRF**; `retrieval/rerank.py` — retrieve 20 → cross-encoder (`ms-marco-MiniLM-L-6-v2`) → keep top 4.
- ✅ **Output:** **v3** row in RESULTS.md (should beat v2 on exact terms like doctor names).

### Day 12 — Routing
- 🧠 **Read:** RAG From Scratch **Part 10 (Routing)**. LangChain docs: *Structured output* (`with_structured_output`).
- 🛠️ **Implement:**
  1. `routing/router.py` — Pydantic `RouteQuery(route: Literal["info","scheduling","services","handoff"])` → logical router.
  2. `routing/semantic_router.py` — embed route descriptions + example queries; cosine match.
  3. Measure **routing accuracy** of both on `expected_route`.
- ✅ **Output:** routing accuracy table (logical vs semantic, accuracy + latency).

### Day 13 — Database for the tools
- 🧠 **Read:** RAG From Scratch **Part 11 (Query Construction)**. SQLite basics if rusty.
- 🛠️ **Implement:** `data/seed_db.py` — tables `doctors(id,name,specialty,days,room)`, `slots(id,doctor_id,date,time,is_booked)`, `appointments(id,patient_name,phone,slot_id,status)`, `beds(ward,total,occupied)`, `bed_waitlist(id,patient_name,phone,ward,status)`, `medicine_stock(name,in_stock)`, `lab_reports(report_id,patient_phone,test,status)`. Seed 25 doctors, 2 weeks of slots, wards, ~40 medicines, ~30 lab reports (all synthetic).
- ✅ **Output:** `hospital.db` + seed script.

### Day 14 — Text-to-SQL tool
- 🧠 **Read:** **CME295 L4** (LLM training). LangChain docs: *Build a Question/Answering system over SQL data*.
- 🛠️ **Implement:** `tools/sql_tools.py` — **safe** tools (not free-form SQL): `find_doctor(specialty)`, `check_slots(doctor_id, date)`, `bed_availability(ward)`, `medicine_stock(name)`, `lab_report_status(report_id)` as `@tool` functions with parameterized queries. Optional: read-only text-to-SQL for open questions, with a `SELECT`-only guard.
- ✅ **Output:** tools answer schedule, bed, medicine-stock and lab-report questions.

### Day 15 — Multi-representation indexing + metadata filters (v4)
- 🧠 **Read:** RAG From Scratch **Part 12 (Multi-Representation)** (+ skim **Part 13 RAPTOR**, **Part 14 ColBERT**).
- 🛠️ **Implement:** `MultiVectorRetriever` — index LLM summaries of each doc, return full doc; add **self-query / metadata filter** by `department`.
- ✅ **Output:** **v4** row in RESULTS.md.

### Day 16 — 🔁 Review + agents theory
- 🧠 **CS224N L10** (RAG & language agents — reasoning/planning, memory, tool use, agent evaluation). Perfect timing: it sets up Phase 3. Re-watch any RAG From Scratch part you're unsure about if time remains.
- 🛠️ Refactor into clean modules; unit tests for RRF, router, SQL tools (`pytest`).
- ✅ **Output:** tests pass, Week 2 learnings note.

---

# PHASE 3 — Make it Agentic (Days 17–28)

### Day 17 — Agent loop from scratch
- 🧠 **Read:** **CS329Z L6 — Agent design patterns** (workflow patterns, ReAct, Reflexion, CodeAct, ReWOO, context management).
- 🛠️ **Implement:** `agents/react_scratch.py` — plain Python ReAct loop: LLM with tool schemas (`search_docs`, `find_doctor`, `check_slots`, `medicine_stock`) → execute tool → append observation → repeat (max 6 steps).
- ✅ **Output:** agent chooses tools by itself; log of its steps.

### Day 18 — LangGraph basics
- 🧠 **Read:** **CS329Z L5 — Frameworks & orchestration** (LangGraph + DSPy live demos, harnesses, observability) + LangChain Academy LangGraph **Module 1** (state, nodes, edges, router, agent) — skim what L5 already covered.
- 🛠️ **Implement:** rebuild Day 17 agent in LangGraph (`StateGraph`, `ToolNode`, `tools_condition`). Draw the graph (`get_graph().draw_mermaid()`).
- ✅ **Output:** same behavior, now a graph.

### Day 19 — Corrective RAG (CRAG)
- 🧠 **Read:** LangGraph tutorial **Corrective RAG**. Paper: **CRAG** (Yan et al., 2024) abstract + Figure 1.
- 🛠️ **Implement:** `agents/info_agent.py` nodes: `retrieve` → `grade_documents` (LLM yes/no relevance, structured output) → if poor: `transform_query` → retry (max 2) → else `generate`.
- ✅ **Output:** info agent fixes bad retrievals.

### Day 20 — Self-RAG
- 🧠 **Read:** LangGraph tutorial **Self-RAG**. Paper: **Self-RAG** (Asai et al., 2023) abstract + Figure 1.
- 🛠️ **Implement:** add `hallucination_grader` (is answer grounded in docs?) + `answer_grader` (does it answer the question?) → regenerate / rewrite / "I'll connect you to staff".
- ✅ **Output:** ungrounded answers caught (test with tricky questions).

### Day 21 — Adaptive RAG → complete Info agent
- 🧠 **Read:** LangGraph tutorial **Adaptive RAG** + **Agentic RAG**.
- 🛠️ **Implement:** combine router + best query translation + hybrid/rerank + CRAG + Self-RAG into one compiled **Info agent** subgraph.
- ✅ **Output:** Info agent passes the 30 info queries; record accuracy.

### Day 22 — Scheduling agent
- 🧠 **Read:** **CS329Z L4 — Tool use & function calling** (function calling, MCP, Toolformer, tool benchmarks). Skim LangGraph Academy **Module 2** (state, reducers).
- 🛠️ **Implement:** `tools/booking.py` — `book_appt(slot_id, patient_name, phone)`, `cancel_appt(appointment_id)`; `agents/scheduling.py` — ReAct agent with find_doctor, check_slots, book, cancel.
- ✅ **Output:** "Book a dermatologist on Monday" works end-to-end.

### Day 23 — Human-in-the-loop
- 🧠 **Read:** LangGraph Academy **Module 3** (breakpoints, `interrupt`, editing state).
- 🛠️ **Implement:** before `book_appt`/`cancel_appt`, graph **pauses** and shows "Confirm: Dr. X, Fri 10:30? (yes/no)"; resume with `Command(resume=...)`. Use a checkpointer (`MemorySaver` / SQLite).
- ✅ **Output:** no booking happens without confirmation.

### Day 24 — Services agent
- 🧠 **Read:** **CS329Z L7 — Memory** (working / episodic / semantic memory, MemGPT-style tiers) — prepares Day 27.
- 🛠️ **Implement:** `agents/services.py` — `bed_availability`, `medicine_stock`, `lab_report_status` tools + RAG over admission/lab/pharmacy docs; answers "Is a general-ward bed free, and is metformin in stock at the pharmacy?"
- ✅ **Output:** 5 services eval queries pass.

### Day 25 — Supervisor (multi-agent)
- 🧠 **Read:** **CS329Z L8 — Multi-agent systems** (orchestrator patterns, handoffs, why multi-agent systems fail). LangGraph Academy **Module 4** (sub-graphs) + LangGraph docs *multi-agent supervisor*.
- 🛠️ **Implement:** `agents/supervisor.py` — supervisor decides next worker (`info` / `scheduling` / `services` / `handoff` / `FINISH`), loops until done, merges final answer. Test the multi-step query: *"Book a cardiologist Friday, what should I bring, and is a bed free if I need admission?"*
- ✅ **Output:** multi-step query solved by 3 agents.

### Day 26 — Safety / Triage agent
- 🧠 **Read:** **CS329Z L17 — Agent safety & guardrails** (prompt injection, red-teaming, sandboxing, human-in-the-loop). *(CME295 L5 moved to Day 28.)*
- 🛠️ **Implement:** `agents/safety.py` — 2 layers: (1) fast **semantic** check against emergency/medical-advice examples, (2) LLM classifier with structured output `{category: emergency|medical_advice|safe}`. Emergency → fixed urgent-care reply (emergency number, ER location). Medical advice → polite refusal + offer to book a doctor. Put it as the **graph entry node**.
- ✅ **Output:** all 15 trap queries handled; **safety accuracy** recorded.

### Day 27 — Memory + handoff
- 🧠 **Read:** **CS224N L14**. LangGraph Academy **Module 5** (long-term memory) — skim. Paper skim: **Lost in the Middle** (Liu et al., 2023).
- 🛠️ **Implement:** thread-based conversation memory (checkpointer + `thread_id`), summarize history after 10 turns; `tools/handoff.py` — creates a ticket row in `tickets` table for complaints/complex cases.
- ✅ **Output:** "Cancel *my* appointment" works using earlier turns.

### Day 28 — 🔁 Review + end-to-end test
- 🧠 **CME295 L5** (SFT, RLHF/DPO — why models refuse). Then review Phase 3 notes; draw the final graph.
- 🛠️ `graph.py` — wire safety → supervisor → agents. Run **all 60+ eval queries** end-to-end; list failures; fix top 5.
- ✅ **Output:** end-to-end pass rate in RESULTS.md.

---

# PHASE 4 — Evaluate + Interface (Days 29–35)

### Day 29 — RAG evaluation with RAGAS
- 🧠 **Read:** **CME295 L6** (reasoning models). RAGAS docs: *faithfulness, answer relevancy, context precision/recall*.
- 🛠️ **Implement:** `eval/eval_ragas.py` — run RAGAS on info queries for v1, v2, v3, v4, agentic.
- ✅ **Output:** RAGAS scores table.

### Day 30 — Agent evaluation
- 🧠 **Read:** **CS329Z L13 — Evaluation fundamentals & benchmark design** (request, environment, stopping criteria, scorer). Then **CME295 L8** (LLM evaluation) — skim the parts L13 already covered.
- 🛠️ **Implement:** `eval/eval_agent.py` — **routing accuracy**, **tool-call accuracy** (right tool + right args), **safety accuracy**, **task success rate**, avg steps, avg latency, avg cost/tokens.
- ✅ **Output:** agent metrics table.

### Day 31 — Ablation + error analysis
- 🧠 **Read:** **CS329Z L15 — LLM-as-judge & eval infrastructure** (judge bias, pass@k vs pass^k). *(CS224N L15 moved to Day 35.)*
- 🛠️ **Implement:** final **ablation table** (v1 → v2 → v3 → v4 → +CRAG → +Self-RAG → full agent). Write 1 paragraph of error analysis: where it still fails and why.
- ✅ **Output:** `eval/RESULTS.md` complete — your resume numbers come from here.

### Day 32 — FastAPI backend
- 🧠 **Read:** **CS224N L16**. FastAPI docs: *First steps*, *Request body*, *Background tasks*.
- 🛠️ **Implement:** `api/main.py` — `POST /chat {thread_id, message}` → graph; returns answer, sources, agent steps, and `pending_confirmation` when HITL interrupts; `POST /confirm`. `GET /health`.
- ✅ **Output:** API tested with `curl` / Swagger UI.

### Day 33 — Streamlit UI
- 🧠 **Read:** **CS224N L12**. Streamlit docs: *chat elements* (`st.chat_message`, `st.chat_input`).
- 🛠️ **Implement:** `ui/app.py` — chat window, **sources expander**, **agent trace expander**, **Confirm / Cancel buttons** for bookings, red banner for emergency replies, disclaimer footer ("not a substitute for medical advice").
- ✅ **Output:** working UI.

### Day 34 — Tracing + robustness
- 🧠 **Read:** **CS224N L13**. LangSmith docs: *tracing quickstart* (free tier) — or use your own logging.
- 🛠️ **Implement:** trace every node (latency, tokens); retries + timeouts on LLM calls; graceful fallback message on errors.
- ✅ **Output:** traces visible; no crashes on bad input.

### Day 35 — 🔁 Review
- 🧠 **CS224N L15**, then review CME295 L4–L8 + CS329Z notes.
- 🛠️ Fix bugs, test 20 random conversations manually, push.
- ✅ **Output:** stable v1.0.

---

# PHASE 5 — Ship + Finish Courses (Days 36–40)

### Day 36 — Docker
- 🧠 **Read:** **CME295 L9** (recap & trends). Docker docs: *Get started* (images, containers, compose).
- 🛠️ **Implement:** `Dockerfile` (API) + `Dockerfile.ui` + `docker-compose.yml`; env vars via `.env`.
- ✅ **Output:** `docker compose up` runs everything.

### Day 37 — Deploy
- 🧠 **Read:** **CS224N L17**.
- 🛠️ **Implement:** deploy (Hugging Face Spaces / Render / Railway). Rate-limit the demo. Optional: Hindi/Bengali support (translate in → answer → translate out).
- ✅ **Output:** live demo link.

### Day 38 — README that sells
- 🧠 **Read:** **CS224N L18** / remaining lecture(s).
- 🛠️ **Implement:** README: one-line pitch, demo GIF, architecture diagram (export LangGraph mermaid), features list, **results tables**, safety design, how to run, tech stack, limitations + future work.
- ✅ **Output:** polished README.

### Day 39 — Write about it
- 🧠 Revise your weakest topics from CS224N + CME295.
- 🛠️ Write a LinkedIn / Medium post: problem → architecture → what improved retrieval most (with numbers) → lessons learned.
- ✅ **Output:** post published or drafted.

### Day 40 — Resume + interview prep
- 🧠 Final review: be able to explain RRF, CRAG vs Self-RAG, logical vs semantic routing, HITL, why hybrid search helped, how you evaluated.
- 🛠️ Add project to resume + GitHub pinned repos using **your real numbers**.
- ✅ **Output:** 🎉 shipped.

---

## 📄 Resume bullets (fill with your measured numbers)
> **MediAssist — Multi-Agent RAG Assistant for Hospital Patient Queries** | LangChain, LangGraph, SQLite, FastAPI, Docker
> - Built a LangGraph **supervisor–specialist multi-agent system** (safety, information, scheduling, services) that plans multi-step patient requests and calls tools incl. SQL lookups, appointment booking with **human-in-the-loop** confirmation, and staff handoff.
> - Developed an **agentic RAG** pipeline (routing, RAG Fusion, hybrid BM25+dense retrieval with cross-encoder re-ranking, Corrective RAG, Self-RAG hallucination checks), improving hit@5 from **[X]% → [Y]%** and RAGAS faithfulness from **[A] → [B]**.
> - Implemented a two-layer safety system for emergency detection and medical-advice refusal with **[Z]%** accuracy on a **[N]-query** adversarial test set; deployed via FastAPI, Streamlit and Docker.

## 🎯 Interview questions you should be able to answer by Day 40
1. Why hybrid search over pure vector search? What does RRF do and why ranks, not scores?
2. Which query-translation method worked best for patient questions, and why?
3. CRAG vs Self-RAG — what does each check?
4. Logical vs semantic routing — which did you use where, and why?
5. How do you stop the agent from booking without consent?
6. How did you evaluate the agent (not just the RAG)?
7. What are the failure cases left, and how would you fix them?
