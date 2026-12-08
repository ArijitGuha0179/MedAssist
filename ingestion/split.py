from langchain_text_splitters import Language, RecursiveCharacterTextSplitter,Language
from ingestion.load import load_docs


def split_docs():
    docs=load_docs()
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN,
        chunk_size=500,
        chunk_overlap=100,
    )
    chunks=splitter.split_documents(docs)
    return chunks
if __name__ == "__main__":
    chunks=split_docs()
    if chunks:
        print(f"Split into {chunks[0].metadata} chunks")