import os
import shutil
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

# Paths
VECTORSTORE_PATH = "data/vectorstore"
UPLOAD_DIR = "data/uploads"

# Embeddings model — loaded once, reused everywhere
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def get_embeddings():
    return embeddings

def ingest_pdf(file_path: str) -> dict:
    """
    Full ingestion pipeline:
    PDF → Load → Split → Embed → Save to FAISS
    """
    # 1. Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Add source metadata to every page
    filename = Path(file_path).name
    for doc in docs:
        doc.metadata["source"] = filename

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    # 3. Load existing vectorstore or create new one
    if os.path.exists(VECTORSTORE_PATH):
        vectorstore = FAISS.load_local(
            VECTORSTORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        # Add new chunks to existing index
        vectorstore.add_documents(chunks)
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)

    # 4. Save updated vectorstore
    vectorstore.save_local(VECTORSTORE_PATH)

    return {
        "filename": filename,
        "pages": len(docs),
        "chunks": len(chunks)
    }

def load_vectorstore() -> FAISS:
    """Load existing vectorstore from disk."""
    if not os.path.exists(VECTORSTORE_PATH):
        raise FileNotFoundError("No vectorstore found. Upload a PDF first.")
    return FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

def clear_vectorstore():
    """Delete vectorstore — fresh start."""
    if os.path.exists(VECTORSTORE_PATH):
        shutil.rmtree(VECTORSTORE_PATH)