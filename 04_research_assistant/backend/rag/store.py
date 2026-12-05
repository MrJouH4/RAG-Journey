"""Document store: two indexed granularities, persisted to disk, cached in memory.

* ``chunks``   — 512-char chunks (the normal retrieval unit, and the "parents")
* ``children`` — 128-char splits of every chunk, each pointing at its parent

Each level has a FAISS index (semantic) and a BM25 index (lexical). Both are
built on ingest and kept in memory, so a query never re-reads PDFs or
rebuilds anything.
"""
import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Callable

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from .models import get_embeddings

DATA_DIR = Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parent.parent / "data")
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
MANIFEST = INDEX_DIR / "manifest.json"

CHUNK_SIZE, CHUNK_OVERLAP = 512, 50
CHILD_SIZE, CHILD_OVERLAP = 128, 16

Predicate = Callable[[dict], bool]
_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Corpus:
    """One retrieval granularity with a dense and a lexical index."""

    def __init__(self, name: str):
        self.name = name
        self.vs: FAISS | None = None
        self.docs: list[Document] = []
        self.bm25: BM25Okapi | None = None

    @property
    def path(self) -> Path:
        return INDEX_DIR / self.name

    def __len__(self):
        return len(self.docs)

    def load(self):
        if self.path.exists():
            self.vs = FAISS.load_local(str(self.path), get_embeddings(), allow_dangerous_deserialization=True)
        self.refresh()

    def save(self):
        if self.vs is not None:
            self.vs.save_local(str(self.path))
        elif self.path.exists():
            shutil.rmtree(self.path)

    def add(self, docs: list[Document]):
        if not docs:
            return
        ids = [d.metadata["chunk_id"] for d in docs]
        if self.vs is None:
            self.vs = FAISS.from_documents(docs, get_embeddings(), ids=ids)
        else:
            self.vs.add_documents(docs, ids=ids)

    def delete_where(self, predicate: Predicate):
        if self.vs is None:
            return
        ids = [i for i, d in self.vs.docstore._dict.items() if predicate(d.metadata)]
        if ids:
            self.vs.delete(ids)
        if not self.vs.docstore._dict:
            self.vs = None

    def refresh(self):
        """Rebuild the in-memory BM25 index from the FAISS docstore."""
        self.docs = list(self.vs.docstore._dict.values()) if self.vs else []
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs]) if self.docs else None

    def get(self, chunk_id: str) -> Document | None:
        return self.vs.docstore._dict.get(chunk_id) if self.vs else None

    # ── search ────────────────────────────────────────────
    def dense(self, query: str, k: int, predicate: Predicate | None = None) -> list[tuple[Document, float]]:
        if self.vs is None:
            return []
        kwargs = {"filter": predicate, "fetch_k": len(self.docs)} if predicate else {}
        hits = self.vs.similarity_search_with_score(query, k=k, **kwargs)
        # unit vectors: squared L2 distance d → cosine similarity 1 - d/2
        return [(doc, float(1 - dist / 2)) for doc, dist in hits]

    def lexical(self, query: str, k: int, predicate: Predicate | None = None) -> list[tuple[Document, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        hits = []
        for i in order:
            if predicate and not predicate(self.docs[i].metadata):
                continue
            hits.append((self.docs[i], float(scores[i])))
            if len(hits) >= k:
                break
        return hits


def _year(metadata: dict) -> int | None:
    raw = str(metadata.get("creationdate") or metadata.get("moddate") or "")
    match = re.search(r"(19|20)\d{2}", raw)
    return int(match.group()) if match else None


class DocumentStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.chunks = Corpus("chunks")
        self.children = Corpus("children")
        self.manifest: dict[str, dict] = {}
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

    def load(self):
        with self.lock:
            self.chunks.load()
            self.children.load()
            self.manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
            # First run after an upgrade: index PDFs that were uploaded before.
            if not self.manifest:
                for pdf in sorted(UPLOAD_DIR.glob("*.pdf")):
                    try:
                        self.ingest_pdf(pdf)
                    except ValueError:
                        pass

    def _save(self):
        self.chunks.save()
        self.children.save()
        MANIFEST.write_text(json.dumps(self.manifest, indent=2))

    def corpus(self, parent_child: bool) -> Corpus:
        return self.children if parent_child else self.chunks

    @property
    def files(self) -> list[dict]:
        return [{"name": name, **info} for name, info in sorted(self.manifest.items())]

    def ingest_pdf(self, path: Path) -> dict:
        pages = PyPDFLoader(str(path)).load()
        filename = path.name
        year = _year(pages[0].metadata) if pages else None
        title = (pages[0].metadata.get("title") or "").strip() if pages else ""
        for p in pages:
            p.metadata = {"source": filename, "page": int(p.metadata.get("page", 0)) + 1, "year": year}

        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        child_splitter = RecursiveCharacterTextSplitter(chunk_size=CHILD_SIZE, chunk_overlap=CHILD_OVERLAP)
        chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
        if not chunks:
            raise ValueError(f"{filename} has no extractable text (is it a scanned PDF?).")

        children = []
        for chunk in chunks:
            chunk.metadata["chunk_id"] = uuid.uuid4().hex
            for text in child_splitter.split_text(chunk.page_content):
                children.append(Document(
                    page_content=text,
                    metadata={**chunk.metadata, "chunk_id": uuid.uuid4().hex, "parent_id": chunk.metadata["chunk_id"]},
                ))

        with self.lock:
            if filename in self.manifest:
                self._delete(filename)
            self.chunks.add(chunks)
            self.children.add(children)
            self.chunks.refresh()
            self.children.refresh()
            self.manifest[filename] = {
                "pages": len(pages), "chunks": len(chunks), "children": len(children),
                "year": year, "title": title,
            }
            self._save()
        return {"name": filename, **self.manifest[filename]}

    def _delete(self, filename: str):
        for corpus in (self.chunks, self.children):
            corpus.delete_where(lambda md: md.get("source") == filename)
            corpus.refresh()
        self.manifest.pop(filename, None)

    def delete_file(self, filename: str) -> bool:
        with self.lock:
            if filename not in self.manifest:
                return False
            self._delete(filename)
            self._save()
        (UPLOAD_DIR / filename).unlink(missing_ok=True)
        return True

    def clear(self):
        with self.lock:
            self.chunks, self.children, self.manifest = Corpus("chunks"), Corpus("children"), {}
            shutil.rmtree(INDEX_DIR, ignore_errors=True)
            shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


store = DocumentStore()
