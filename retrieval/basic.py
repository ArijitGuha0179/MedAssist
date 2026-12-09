from config import CHROMA_DIR, get_embeddings
from langchain_chroma import Chroma


def get_retriever(k: int = 4):
    store = Chroma(persist_directory=CHROMA_DIR, embedding_function=get_embeddings())
    return store.as_retriever(search_kwargs={"k": k})
if __name__ == "__main__":
    retriever = get_retriever()
    results = retriever.invoke("Who is the Doctor in cardiology?")
    print(f"Found {len(results)} similar documents:")