import os
import shutil
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import config

def load_docs():
    docs = []
    for name in os.listdir(config.DATA_DIR):
        path = os.path.join(config.DATA_DIR, name)
        if name.lower().endswith(".pdf"):
            docs += PyPDFLoader(path).load()
        elif name.lower().endswith(".txt"):
            docs += TextLoader(path, encoding = "utf-8").load()
    return docs

def main():
    docs = load_docs()
    print(f"Loaded {len(docs)} document pages.")

    splitter = RecursiveCharacterTextSplitter(chunk_size = config.CHUNK_SIZE, chunk_overlap = config.CHUNK_OVERLAP)

    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    if os.path.exists(config.DB_DIR):
        shutil.rmtree(config.DB_DIR)

    emb = HuggingFaceEmbeddings(model_name = config.EMBED_MODEL)
    Chroma.from_documents(chunks, emb, persist_directory="config.DB_DIR")
    print("Vector database saved to ", config.DB_DIR)


if __name__ == "__main__":
    main()



    
