"""v1 RAG chain (Day 5): retrieve -> prompt -> LLM -> string answer, built with LCEL."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from config import get_llm
from retrieval.basic import get_retriever

SYSTEM_PROMPT = (
    "You are MediAssist, the help desk assistant of City Care Government Hospital. "
    "Answer ONLY using the context below. "
    "After the answer, cite the source file(s) you used, like (Source: visitor_rules.md). "
    "If the answer is not in the context, say \"I don't know\" and suggest calling "
    "the enquiry desk at 033-4000-1000. Never give medical advice."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def format_docs(docs):
    """Join the retrieved chunks into one string, each labelled with its file name."""
    return "\n\n".join(f"[Source: {d.metadata['file']}]\n{d.page_content}" for d in docs)


def build_rag_chain(k: int = 4):
    """question (str) -> answer (str)."""
    return (
        {"context": get_retriever(k) | format_docs, "question": RunnablePassthrough()}
        | prompt
        | get_llm()
        | StrOutputParser()
    )


if __name__ == "__main__":
    # test
    chain = build_rag_chain()
    for q in [
        "What are the ICU visiting hours?",
        "Who is the head of the cardiology department?",
        "Do you have a swimming pool?",  
    ]:
        print(f"Q: {q}\nA: {chain.invoke(q)}\n")
