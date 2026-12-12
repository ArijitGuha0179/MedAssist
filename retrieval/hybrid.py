from langchain_community.retrievers import BM25Retriever
from retrieval.basic import get_retriever
from retrieval.query_translation import reciprocal_rank_fusion
from ingestion.split import split_docs
from langchain_core.runnables import RunnableLambda

import re


def tokenize_text(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

def get_hybrid_retriever(k: int = 4, n_queries: int = 10):
    """Combine BM25 and vector search results using Reciprocal Rank Fusion (RRF)."""
    chunks=split_docs()
    bm25_retriever = BM25Retriever.from_documents(chunks,preprocess_func=tokenize_text, k=n_queries)
    vector_retriever = get_retriever(n_queries)

    def hybrid_retriever(query: str):
        # Get results from both retrievers
        bm25_results = bm25_retriever.invoke(query)
        vector_results = vector_retriever.invoke(query)

        # Combine results using RRF
        combined_results = reciprocal_rank_fusion([bm25_results, vector_results], k=60)[:k]
        return combined_results

    return RunnableLambda(hybrid_retriever)