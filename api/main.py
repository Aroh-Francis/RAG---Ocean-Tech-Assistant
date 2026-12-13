from pathlib import Path
from shutil import copyfileobj

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.config import DATA_DIR
from app.generate import llm
from app.ingest import ingest_pdf
from app.retrieve import retrieve


app = FastAPI(
    title="RAG Ocean Technology Assistant",
    description="Ingest an ocean technology PDF and query it with RAG.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        description="Question to answer using the retrieved PDF passages.",
        examples=["What does the document say about ocean energy?"],
    )


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class IngestResponse(BaseModel):
    source: str = Field(..., description="Path of the saved PDF.")
    pages: int = Field(..., description="Number of PDF pages read.")
    chunks: int = Field(..., description="Number of chunks added to Chroma.")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    """Send browser visits to the interactive API documentation."""
    return RedirectResponse(url="/docs")


@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest a PDF",
    description="Upload a PDF. It will be stored in data/, split into 110-token chunks, embedded, and added to Chroma.",
)
async def ingest(
    file: UploadFile = File(
        ...,
        description="Text-extractable PDF to ingest.",
    ),
) -> IngestResponse:
    """Read a PDF, chunk its pages, and add the chunks to the vector store."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = DATA_DIR / file.filename

    with destination.open("wb") as output:
        copyfileobj(file.file, output)

    result = ingest_pdf(str(destination))
    return IngestResponse(**result)


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the ingested knowledge base",
    description="Embed the question, retrieve the top three chunks, and generate a source-grounded answer.",
)
async def query(request: QueryRequest) -> QueryResponse:
    """Retrieve similar chunks and generate a concise answer."""
    retrieved_chunks, context = retrieve(request.query)
    answer = llm(request.query, context)
    sources = [
        {
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "score": score,
            "content": doc.page_content,
        }
        for doc, score in retrieved_chunks
    ]
    return QueryResponse(answer=answer, sources=sources)
