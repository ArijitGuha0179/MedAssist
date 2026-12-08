"""Shared configuration: one place to create the LLM and embeddings.

Every module imports from here, so switching models later is a one-line change in .env.
"""
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3-32b")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
DB_PATH = os.getenv("DB_PATH", "data/hospital.db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # free, runs locally


def get_llm(temperature: float = 0.0) -> ChatGroq:
    """Return the chat model used by all agents (reads GROQ_API_KEY from .env).

    temperature=0 keeps routers/graders deterministic.
    For Qwen3, reasoning_format="hidden" stops <think>...</think> text leaking into answers.
    Other models (e.g. openai/gpt-oss-120b) return reasoning separately, so it isn't set for them.
    """
    extra = {"reasoning_format": "hidden"} if "qwen" in LLM_MODEL.lower() else {}
    return ChatGroq(model=LLM_MODEL, temperature=temperature, **extra)


def get_embeddings():
    """Return the local embedding model (free)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,model_kwargs={"device": "cpu"},encode_kwargs={"normalize_embeddings": True})


if __name__ == "__main__":
    # Quick smoke test: python config.py
    print(get_llm().invoke("Say hello from City Care Hospital in one sentence.").content)
