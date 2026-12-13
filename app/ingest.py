from collections import Counter
import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.vectorstore import vectorstore


def generate_id(docs: list[Document]) -> list[str]:
    page_chunk_counts: dict[tuple[str, int], int] = {}
    ids = []

    for doc in docs:
        source = str(doc.metadata.get("source", ""))
        page = int(doc.metadata.get("page", 0))
        page_key = (source, page)
        chunk_index = page_chunk_counts.get(page_key, 0)
        page_chunk_counts[page_key] = chunk_index + 1
        identity = f"{source}\0{page}\0{chunk_index}"
        ids.append(hashlib.sha256(identity.encode()).hexdigest())

    return ids


def read_pdf_file(filename: str) -> list[Document]:
    docs: list[Document] = []
    reader = PdfReader(filename)
    source = Path(filename).name

    for i, page in enumerate(reader.pages):
        doc = Document(
            page_content=page.extract_text() or "",
            metadata={"source": source, "page": i + 1},
        )
        docs.append(doc)

    return docs


def ingest_pdf(filename: str) -> dict[str, int | str]:
    docs = read_pdf_file(filename)
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    ids = generate_id(chunks)
    source = Path(filename).name
    existing = vectorstore.get(include=["metadatas", "documents"])
    existing_by_source: dict[str, list[tuple[str, int, str]]] = {}

    for existing_id, metadata, content in zip(
        existing["ids"],
        existing["metadatas"] or [],
        existing["documents"] or [],
    ):
        existing_source = str((metadata or {}).get("source", ""))
        if Path(existing_source).name != source:
            continue

        page = int((metadata or {}).get("page", 0))
        existing_by_source.setdefault(existing_source, []).append(
            (existing_id, page, content or "")
        )

    current_chunks = Counter(
        (int(chunk.metadata.get("page", 0)), chunk.page_content)
        for chunk in chunks
    )
    stale_ids: set[str] = set()
    for existing_source, records in existing_by_source.items():
        if existing_source == source:
            stale_ids.update(record_id for record_id, _, _ in records)
            continue

        remaining_chunks = current_chunks.copy()
        for record_id, page, content in records:
            chunk_key = (page, content)
            if remaining_chunks[chunk_key] > 0:
                stale_ids.add(record_id)
                remaining_chunks[chunk_key] -= 1

    stale_ids.difference_update(ids)
    vectorstore.add_documents(chunks, ids=ids)
    if stale_ids:
        vectorstore.delete(ids=list(stale_ids))

    return {
        "source": filename,
        "pages": len(docs),
        "chunks": len(chunks),
    }
