import os
import shutil
import sys
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import config

def load_docs(data_dir: str = config.DATA_DIR):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    docs = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            continue

        loaded = []
        if name.lower().endswith(".pdf"):
            loaded = PyPDFLoader(path).load()
        elif name.lower().endswith(".txt"):
            loaded = TextLoader(path, encoding="utf-8").load()

        for doc in loaded:
            doc.metadata["source"] = os.path.basename(path)
            if name.lower().endswith(".pdf") and "page" in doc.metadata:
                doc.metadata["page_number"] = int(doc.metadata["page"]) + 1
        docs.extend(loaded)
    return docs

def main():
    docs = load_docs()
    print(f"Loaded {len(docs)} document page(s) from '{config.DATA_DIR}'.")
    if not docs:
        print("Error: No .pdf or .txt documents found. Existing vector DB was left untouched.")
        sys.exit(1)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunk(s).")
    if not chunks:
        print("Error: Splitting produced 0 chunks. Existing vector DB was left untouched.")
        sys.exit(1)

    if os.path.exists(config.DB_DIR):
        try:
            shutil.rmtree(config.DB_DIR)
        except OSError as exc:
            print(
                f"Error: Could not remove existing '{config.DB_DIR}' ({exc}). "
                "Stop any running Streamlit/FastAPI process and try again."
            )
            sys.exit(1)

    emb = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
    Chroma.from_documents(chunks, emb, persist_directory=config.DB_DIR)
    print(f"Vector database saved to '{config.DB_DIR}'.")


if __name__ == "__main__":
    main()
