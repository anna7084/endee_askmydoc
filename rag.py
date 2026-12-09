"""AskMyDocs: all the logic in one file.

How it works (Retrieval-Augmented Generation):
  1. READ    a document (PDF / TXT / MD) and split it into small overlapping chunks.
  2. EMBED   each chunk into a 768-number vector with Gemini (similar meaning -> similar vectors).
  3. STORE   the vectors in the Endee vector database, with the chunk text as metadata
             and the document name as a filter field.
  4. SEARCH  embed the user's question and ask Endee for the most similar chunks
             (optionally only inside chosen documents, using an Endee filter).
  5. ANSWER  give those chunks to Gemini and ask it to answer ONLY from them, citing [1], [2]...
"""
from __future__ import annotations

import io
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from endee import Endee

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

ENDEE_URL = os.getenv("ENDEE_URL") or "http://localhost:8080/api/v1"
ENDEE_TOKEN = os.getenv("ENDEE_TOKEN") or ""
INDEX_NAME = os.getenv("ENDEE_INDEX") or "askmydocs"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or ""
CHAT_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.6-flash"
EMBED_MODEL = "gemini-embedding-001"
DIM = 768
CHUNK_CHARS, OVERLAP_CHARS = 600, 120
REGISTRY = ROOT / "documents.json"  # small local list of indexed documents (for the UI)


# ---------------------------------------------------------------- 1. read + chunk
def read_file(name: str, data: bytes) -> list[tuple[int, str]]:
    """Returns [(page_number, text)]. Text files count as a single page."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    return [(1, data.decode("utf-8", errors="ignore"))]


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Split on sentence boundaries into ~size-character chunks that overlap a little,
    so an idea cut at a boundary still appears whole in one of the chunks."""
    text = re.sub(r"^#+\s*(.+?)\s*$", r"\1.", text, flags=re.M)  # markdown headings -> short sentences
    text = re.sub(r"[ \t]+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks, current = [], ""
    for s in (s.strip() for s in sentences):
        if not s:
            continue
        if current and len(current) + len(s) + 1 > size:
            chunks.append(current)
            current = current[-overlap:].split(" ", 1)[-1] + " " + s  # carry the tail over
        else:
            current = f"{current} {s}".strip()
    if current:
        chunks.append(current)
    return chunks


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")[:60] or "doc"


# ---------------------------------------------------------------- 2. embed (Gemini)
_genai = None


def gemini():
    global _genai
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file.")
    if _genai is None:
        from google import genai

        _genai = genai.Client(api_key=GEMINI_API_KEY)
    return _genai


def embed(texts: list[str], task: str) -> list[list[float]]:
    """task = RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions.
    Vectors are L2-normalised so cosine similarity works well."""
    from google.genai import types

    out = []
    for i in range(0, len(texts), 50):  # batch requests
        for attempt in range(5):
            try:
                res = gemini().models.embed_content(
                    model=EMBED_MODEL, contents=texts[i:i + 50],
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=DIM))
                break
            except Exception as e:  # rate limit etc.: wait and retry
                if attempt == 4:
                    raise
                print(f"  Gemini busy ({type(e).__name__}), retrying...")
                time.sleep(2 ** attempt * 3)
        for e in res.embeddings:
            v = np.asarray(e.values, dtype=np.float32)
            out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out


# ---------------------------------------------------------------- 3. store (Endee)
_client = None


def endee() -> Endee:
    global _client
    if _client is None:
        _client = Endee(ENDEE_TOKEN) if ENDEE_TOKEN else Endee()
        _client.set_base_url(ENDEE_URL)
    return _client


def index_names() -> list[str]:
    res = endee().list_indexes()
    items = res.get("indexes", res) if isinstance(res, dict) else res
    return [i.get("name") if isinstance(i, dict) else str(i) for i in items]


def get_index():
    """Create the Endee index on first use: 768-d, cosine similarity, INT8-compressed vectors."""
    if INDEX_NAME not in index_names():
        endee().create_index(name=INDEX_NAME, dimension=DIM, space_type="cosine", precision="int8")
    return endee().get_index(name=INDEX_NAME)


def load_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}


def save_registry(reg: dict) -> None:
    REGISTRY.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def add_document(name: str, data: bytes) -> dict:
    """Read -> chunk -> embed -> upsert into Endee. Re-adding a file replaces its old chunks."""
    doc = slug(name)
    pieces = [(page, c) for page, text in read_file(name, data) for c in chunk_text(text)]
    if not pieces:
        raise ValueError(f"No text found in {name} (scanned PDFs without text are not supported).")
    vectors = embed([c for _, c in pieces], "RETRIEVAL_DOCUMENT")
    index = get_index()
    if doc in load_registry():
        try:
            index.delete_with_filter([{"doc": {"$eq": doc}}])  # remove the previous version
        except Exception:
            pass
    index.upsert([{
        "id": f"{doc}-{i}",
        "vector": vec,
        "meta": {"text": text, "file": name, "page": page},  # returned with search results
        "filter": {"doc": doc},                                # used to search inside one document
    } for i, ((page, text), vec) in enumerate(zip(pieces, vectors))])
    reg = load_registry()
    reg[doc] = {"file": name, "chunks": len(pieces), "added": datetime.now().strftime("%Y-%m-%d %H:%M")}
    save_registry(reg)
    return {"doc": doc, "chunks": len(pieces)}


def remove_document(doc: str) -> None:
    get_index().delete_with_filter([{"doc": {"$eq": doc}}])
    reg = load_registry()
    reg.pop(doc, None)
    save_registry(reg)


# ---------------------------------------------------------------- 4. search (Endee)
def search(question: str, top_k: int = 4, docs: list[str] | None = None) -> list[dict]:
    qvec = embed([question], "RETRIEVAL_QUERY")[0]
    flt = None
    if docs:
        flt = [{"doc": {"$eq": docs[0]}}] if len(docs) == 1 else [{"doc": {"$in": docs}}]
    hits = get_index().query(vector=qvec, top_k=top_k, filter=flt)
    return [{"score": round(float(h["similarity"]), 3), **(h.get("meta") or {})} for h in hits]


# ---------------------------------------------------------------- 5. answer (Gemini)
PROMPT = """Answer the question using ONLY the numbered sources below.
Cite sources inline like [1] or [2][3]. If the sources do not contain the answer,
reply exactly: "I couldn't find that in your documents."

Sources:
{sources}

Question: {question}
Answer:"""


def ask(question: str, top_k: int = 4, docs: list[str] | None = None) -> dict:
    sources = search(question, top_k, docs)
    if not sources:
        return {"answer": "No documents indexed yet. Add a document first.", "sources": []}
    context = "\n\n".join(f"[{i}] ({s['file']}, page {s['page']}) {s['text']}" for i, s in enumerate(sources, 1))
    res = gemini().models.generate_content(model=CHAT_MODEL, contents=PROMPT.format(sources=context, question=question))
    return {"answer": (res.text or "").strip(), "sources": sources}
