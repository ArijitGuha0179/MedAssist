from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

def load_docs():
    loader = DirectoryLoader(
        path=str(DOCS_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True},
        show_progress=True,
    )
    return loader.load()
    



if __name__ == "__main__":
    docs=load_docs()
    print(f"Loaded {len(docs)} documents")
