from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever
from retrieval.hybrid import get_hybrid_retriever

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

def rerank_retriever(base_retriever=None, k=4):
    """Rerank the results of a base retriever using a cross-encoder model."""
    if base_retriever is None:
        base_retriever = get_hybrid_retriever(k=20, n_queries=20)
    cross_encoder = HuggingFaceCrossEncoder(model_name=RERANK_MODEL, model_kwargs={"device": "cpu"})
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=k)
    return ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)