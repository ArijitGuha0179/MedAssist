"""Shared configuration: one place to create the LLM and embeddings.

Every module imports from here, so switching models later is a one-line change in .env.
"""
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3-32b")
SMALL_LLM_MODEL = os.getenv("SMALL_LLM_MODEL", "openai/gpt-oss-20b")   # graders/rewriters: separate, higher free quota
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
DB_PATH = os.getenv("DB_PATH", "data/hospital.db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # free, runs locally


def get_llm(temperature: float = 0.0, model: str | None = None) -> ChatGroq:
    """Return the chat model used by all agents (reads GROQ_API_KEY from .env).

    temperature=0 keeps routers/graders deterministic.
    For Qwen3, reasoning_format="hidden" stops <think>...</think> text leaking into answers.
    Other models (e.g. openai/gpt-oss-120b) return reasoning separately, so it isn't set for them.
    model: override LLM_MODEL (e.g. a smaller model for graders).
    """
    model = model or LLM_MODEL
    extra = {"reasoning_format": "hidden"} if "qwen" in model.lower() else {}
    # max_retries: on a 429 (free tier: 10 requests/min per model) wait and retry instead of crashing
    return ChatGroq(model=model, temperature=temperature, max_retries=5, **extra)


def get_small_llm(temperature: float = 0.0) -> ChatGroq:
    """Small, fast model for yes/no grading and query rewriting (its own Groq rate limit)."""
    return get_llm(temperature, model=SMALL_LLM_MODEL)


def get_embeddings():
    """Return the local embedding model (free)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,model_kwargs={"device": "cpu"},encode_kwargs={"normalize_embeddings": True})


if __name__ == "__main__":
    # Quick smoke test: python config.py
    print(get_llm().invoke("Say hello from City Care Hospital in one sentence.").content)
