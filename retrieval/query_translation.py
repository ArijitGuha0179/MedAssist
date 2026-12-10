from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate

from config import get_llm
from retrieval.basic import get_retriever
from langchain_core.load import dumps, loads

MULTI_QUERY_PROMPT = PromptTemplate.from_template(
    "You are helping search the documents of City Care Government Hospital "
    "(timings, departments, doctors, policies, services).\n"
    "Write {n} different versions of the patient's question below, so that together "
    "they find all the relevant documents in a vector database. Use different wording, "
    "synonyms (e.g. 'heart' -> 'cardiology') and the hospital terms a document would use.\n"
    "Rules: keep the original meaning, write exactly {n} questions, one per line, "
    "no numbering, no bullets, no blank lines, no extra text.\n\n"
    "Patient question: {question}"
)


def get_multi_query_retriever(k: int = 4, n_queries: int = 5):
    """LLM writes n_queries rewrites; search with original + rewrites (k each); return the unique union."""
    return MultiQueryRetriever.from_llm(
        retriever=get_retriever(k),
        llm=get_llm(),
        prompt=MULTI_QUERY_PROMPT.partial(n=str(n_queries)),
        include_original=True,      # also search with the user's own question
    )
def reciprocal_rank_fusion(results: list[list], k=60):
    """ Reciprocal_rank_fusion that takes multiple lists of ranked documents 
        and an optional parameter k used in the RRF formula """
    
    # Initialize a dictionary to hold fused scores for each unique document
    fused_scores = {}

    # Iterate through each list of ranked documents
    for docs in results:
        # Iterate through each document in the list, with its rank (position in the list)
        for rank, doc in enumerate(docs):
            # Convert the document to a string format to use as a key (assumes documents can be serialized to JSON)
            doc_str = dumps(doc)
            # If the document is not yet in the fused_scores dictionary, add it with an initial score of 0
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0
            # Retrieve the current score of the document, if any
            previous_score = fused_scores[doc_str]
            # Update the score of the document using the RRF formula: 1 / (rank + k)
            fused_scores[doc_str] += 1 / (rank + k)

    # Sort the documents based on their fused scores in descending order to get the final reranked results
    reranked_results =[loads(doc) for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)]

    # Return the reranked results as a list of tuples, each containing the document and its fused score
    return reranked_results

def rag_fusion_search(question, mq_retriever, k: int = 4):
    """RAG Fusion: same rewrites as multi-query, but merged with RRF instead of a union."""
    rewrites = mq_retriever.llm_chain.invoke({"question": question})   # list of strings (1 LLM call)
    queries = [question] + rewrites                                     # keep the original

    ranked_lists = []
    for q in queries:
        ranked_lists.append(mq_retriever.retriever.invoke(q))          # top-k chunks per query

    return reciprocal_rank_fusion(ranked_lists)[:k]

if __name__ == "__main__":
    import logging

    logging.basicConfig()
    logging.getLogger("langchain_classic.retrievers.multi_query").setLevel(logging.INFO)  # show generated queries

    retriever = get_multi_query_retriever(n_queries=4)
    docs = retriever.invoke("When can I see my father in the ICU?")
    print([d.metadata["file"] for d in docs])
