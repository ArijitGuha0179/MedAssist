import shutil

from langchain_chroma import Chroma

from config import CHROMA_DIR, get_embeddings
from ingestion.split import split_docs


def build_index():
    """Split the docs, embed every chunk and save a fresh Chroma index to CHROMA_DIR."""
    raw_chunks = split_docs()
    # calling the embedding model to create embeddings for the chunks of text
    embeddings = get_embeddings()
    # delete the old index first so chunks are not added twice
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    # creating a Chroma vector store from the documents and embeddings
    vector_store = Chroma.from_documents(
        documents=raw_chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vector_store


if __name__ == "__main__":
    vector_store = build_index()
    results = vector_store.similarity_search("Who is the Doctor in cardiology?", k=3)
    print(f"Found {len(results)} similar documents:")
