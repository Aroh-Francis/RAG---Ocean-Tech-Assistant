from langchain_core.documents import Document

from app.config import TOP_K
from app.vectorstore import vectorstore


def retrieve(query: str) -> tuple[list[tuple[Document, float]], str]:
    retrieved_chunks = vectorstore.similarity_search_with_score(
        query,
        k=TOP_K,
    )
    parts: list[str] = []

    for i, (doc, score) in enumerate(retrieved_chunks):
        page = doc.metadata.get("page", "?")
        parts.append(
            f"Source {i + 1} | page {page} | "
            f"cosine similarity {score: .3f}\n{doc.page_content}"
        )

    context = "\n\n_____\n\n".join(parts)
    return retrieved_chunks, context
