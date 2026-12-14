import re
import shutil
import uuid

from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document

from config import get_embeddings, get_llm
from ingestion.load import load_docs

import re
import sqlite3

from config import DB_PATH

# Every word that points to one department: the Day 14 keywords, the department names, and the doctors' names
with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
    DEPT_WORDS = dict(conn.execute("SELECT keyword, department FROM department_keywords"))
    for (dept,) in conn.execute("SELECT DISTINCT department FROM doctors"):
        DEPT_WORDS[dept.lower()] = dept
    for name, dept in conn.execute("SELECT name, department FROM doctors"):
        DEPT_WORDS[name.lower().replace("dr. ", "")] = dept


def find_department(question):
    """Return the one department the question points to, or None (no match, or more than one)."""
    q = question.lower()
    found = {dept for word, dept in DEPT_WORDS.items() if re.search(rf"\b{re.escape(word)}\b", q)}
    return found.pop() if len(found) == 1 else None

def get_multi_rep_retriever(question=None):
    search_kwargs = {"k": 4}
    department=find_department(question) if question else None
    if department:
        search_kwargs["filter"] = {"$or": [{"department": department},
                                           {"doc_type": {"$ne": "department"}}]}
    return MultiVectorRetriever(
        vectorstore=Chroma(persist_directory="chroma_summaries", embedding_function=get_embeddings()),
        byte_store=LocalFileStore("docstore"),   # full docs, kept on disk
        id_key="doc_id",
        search_kwargs=search_kwargs,
    )

'''
rebuilds the search index so that the retriever searches on short texts but returns full texts.
FAQ: one document is split into many Q&As, and each Q&A gets its own id.
Other docs: one document gets one summary and one id.

'''
def build_multi_rep_index():
    shutil.rmtree("chroma_summaries", ignore_errors=True)
    shutil.rmtree("docstore", ignore_errors=True)
    retriever = get_multi_rep_retriever()
    llm = get_llm()

    for doc in load_docs():
        if doc.metadata["doc_type"] == "faq":
            # FAQ: each Q&A is short and already a good search target, so index it as-is
            for qa in re.split(r"\n\s*\n(?=\*\*Q)", doc.page_content)[1:]:
                doc_id = str(uuid.uuid4())
                retriever.vectorstore.add_documents([Document(qa, metadata={**doc.metadata, "doc_id": doc_id})])
                retriever.docstore.mset([(doc_id, Document(qa, metadata=doc.metadata))])
        else:
            # Other docs: search on an LLM summary, return the full doc
            summary = llm.invoke(f"Summarize this hospital document in 2-3 sentences:\n\n{doc.page_content}").content
            doc_id = str(uuid.uuid4())
            retriever.vectorstore.add_documents([Document(summary, metadata={**doc.metadata, "doc_id": doc_id})])
            retriever.docstore.mset([(doc_id, doc)])


if __name__ == "__main__":
    build_multi_rep_index()
    retriever = get_multi_rep_retriever()
    print([d.metadata["file"] for d in retriever.invoke("Who is the doctor in cardiology?")])