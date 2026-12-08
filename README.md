# MediAssist 🏥

**A multi-agent Agentic RAG assistant that answers patient queries for a hospital.**

> ⚠️ Uses a **fictional hospital** ("City Care Government Hospital", where all services are free) and **synthetic data only**. Not a substitute for medical advice.

## What it does
Patients ask in natural language; MediAssist answers from hospital documents (RAG) or takes actions with tools:
- Hospital info — timings, departments, admission, visitor and lab policies (Agentic RAG)
- Doctor availability and appointment booking (SQL tools + human-in-the-loop confirmation)
- Hospital services — bed availability & waiting list, free-pharmacy medicine stock, lab report status (SQL + RAG)
- Emergency detection and medical-advice refusal (safety agent)

## Architecture
```
Patient message
   ↓
SAFETY / TRIAGE agent ── emergency → urgent-care reply │ medical advice → refuse
   ↓
SUPERVISOR agent (LangGraph) — plans, delegates, loops until done
   ├── INFO agent       : route → retrieve → grade → rewrite → generate → hallucination check
   ├── SCHEDULING agent : find_doctor, check_slots, book/cancel (with confirmation)
   ├── SERVICES agent   : bed_availability, medicine_stock, lab_report_status + services RAG
   └── handoff tool     : complex case → staff ticket
   ↓
Answer + citations + agent trace + memory
```

## Project structure
```
data/docs/     synthetic hospital documents
ingestion/     loading, splitting, indexing
retrieval/     query translation, hybrid search, re-ranking
routing/       logical + semantic routers
tools/         SQL tools, booking, handoff
agents/        safety, supervisor, info, scheduling, services
eval/          eval set + evaluation scripts + RESULTS.md
api/           FastAPI backend
ui/            Streamlit chat UI
tests/         unit tests
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your API key
```

## Results
_Coming soon — see `eval/RESULTS.md`._

## Tech stack
LangChain · LangGraph · Chroma · BM25 · sentence-transformers · SQLite · RAGAS · FastAPI · Streamlit · Docker
