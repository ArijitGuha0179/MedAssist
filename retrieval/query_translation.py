from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import (ChatPromptTemplate, FewShotChatMessagePromptTemplate,
                                    PromptTemplate)


from config import get_llm
from retrieval.basic import get_retriever
from langchain_core.load import dumps, loads
from langchain_core.output_parsers import StrOutputParser
import re
from rag.chain import  format_docs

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

## Multi-query retriever
def get_multi_query_retriever(k: int = 4, n_queries: int = 5):
    """LLM writes n_queries rewrites; search with original + rewrites (k each); return the unique union."""
    return MultiQueryRetriever.from_llm(
        retriever=get_retriever(k),
        llm=get_llm(),
        prompt=MULTI_QUERY_PROMPT.partial(n=str(n_queries)),
        include_original=True,      # also search with the user's own question
    )
## RAG Fusion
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

def interleave(ranked_lists):
    """Round-robin merge (all rank-1s, then rank-2s, ...), duplicates removed."""
    seen, merged = set(), []
    for rank in range(max(len(r) for r in ranked_lists)):
        for ranked in ranked_lists:
            if rank < len(ranked):
                key = (ranked[rank].metadata["file"], ranked[rank].page_content)
                if key not in seen:
                    seen.add(key)
                    merged.append(ranked[rank])
    return merged

## Decompostion
# Leading list markers the LLM might add: "1. ", "2) ", "- ", "* ", "• "
LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")
DECOMPOSE_PROMPT = PromptTemplate.from_template(
    "Split the patient's question into the separate sub-questions it contains, "
    "each one answerable on its own. If it asks only one thing, return it unchanged. "
    "At most 3 sub-questions, one per line, no numbering, no extra text.\n\n"
    "Question: {question}"
)

def decompose_question(question: str, llm) -> list[str]:
    chain = DECOMPOSE_PROMPT | llm | StrOutputParser()
    output = chain.invoke({"question": question})
    return [LIST_MARKER.sub("", line).strip() for line in output.splitlines() if line.strip()]

SYNTHESIZE_PROMPT = PromptTemplate.from_template(
    "Here are sub-questions and their answers:\n\n{qa_pairs}\n\n"
    "Using only these, answer the original question: {question}\n"
    "Keep the source citations."
)

def answer_with_decomposition(question: str, k: int = 4) -> str:
    """Decomposition (answer individually): split → answer each sub-question → combine."""
    llm = get_llm()
    retriever = get_retriever(k)
    sub_questions = decompose_question(question, llm)[:3]         # Get Questions
    return interleave([retriever.invoke(sq) for sq in sub_questions])[:k]




## HyDE (Hypothetical Document Embeddings)
# The LLM writes a FAKE passage that looks like a hospital document; we search with the
# passage instead of the question (document-to-document similarity). The fake passage is
# only used for searching - the answer is generated from the REAL retrieved chunks.
HYDE_PROMPT = ChatPromptTemplate.from_template(
    "Write a short passage (3-5 sentences) from the information documents of a "
    "government hospital that would answer the patient's question below. Write it in the "
    "style of a hospital policy / department / FAQ document. If you don't know the exact "
    "details, write plausible ones - this passage is only used for search.\n\n"
    "Question: {question}\n"
    "Passage:"
)

HYDE_RESPONSE_PROMPT = ChatPromptTemplate.from_template(
    "You are MediAssist, the help desk assistant of City Care Government Hospital. "
    "Answer ONLY using the context below. "
    "Cite the source file(s) you used, like (Source: policy_visitors.md). "
    "If the answer is not in the context, say \"I don't know\". Never give medical advice.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def get_hyde_retriever(k: int = 4):
    """{"question": str} -> hypothetical passage (1 LLM call) -> top-k REAL chunks."""
    generate_hypothetical_doc = HYDE_PROMPT | get_llm() | StrOutputParser()
    return generate_hypothetical_doc | get_retriever(k)


def build_hyde_chain(k: int = 4):
    """HyDE RAG: retrieve with a hypothetical passage, answer from the real chunks.

    Input: {"question": str}  ->  output: answer (str).
    """
    return (
        {
            "context": get_hyde_retriever(k) | format_docs,
            "question": lambda x: x["question"],
        }
        | HYDE_RESPONSE_PROMPT
        | get_llm()
        | StrOutputParser()
    )


if __name__ == "__main__":
    import logging

    logging.basicConfig()
    logging.getLogger("langchain_classic.retrievers.multi_query").setLevel(logging.INFO)  # show generated queries

    retriever = get_multi_query_retriever(n_queries=4)
    docs = retriever.invoke("When can I see my father in the ICU?")
    print([d.metadata["file"] for d in docs])
    print(decompose_question("What are the ICU visiting hours and is parking free?", get_llm()))
    print(answer_with_decomposition("What are the ICU visiting hours and is parking free?"))
    