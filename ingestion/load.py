from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"

# Official department names, exactly as in data/HOSPITAL_SPEC.md (filename part -> name)
DEPARTMENTS = {
    "cardiology": "Cardiology",
    "orthopedics": "Orthopedics",
    "neurology": "Neurology",
    "pediatrics": "Pediatrics",
    "gynecology_obstetrics": "Gynecology & Obstetrics",
    "dermatology": "Dermatology",
    "ent": "ENT",
    "general_medicine": "General Medicine",
    "radiology": "Radiology",
    "emergency_trauma": "Emergency & Trauma",
}

# Filename prefix -> doc_type label
DOC_TYPES = {
    "dept": "department",
    "policy": "policy",
    "service": "service",
    "faq": "faq",
}

def load_docs():
    loader = DirectoryLoader(
        path=str(DOCS_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True},
        show_progress=True,
    )
    docs=loader.load()
    for doc in docs:
        name=Path(doc.metadata["source"]).name
        stem=Path(name).stem
        doc.metadata["file"]=name
        # doc_type comes from the filename prefix: dept_, policy_, service_ or faq
        prefix = stem.split("_")[0]
        if prefix not in DOC_TYPES:
            raise ValueError(f"{name}: unknown prefix '{prefix}', expected one of {list(DOC_TYPES)}")
        doc.metadata["doc_type"] = DOC_TYPES[prefix]
        if prefix == "dept":
            doc.metadata["department"] = DEPARTMENTS[stem.removeprefix("dept_")]
    return docs




if __name__ == "__main__":
    docs=load_docs()
    print(f"Loaded {len(docs)} documents")
