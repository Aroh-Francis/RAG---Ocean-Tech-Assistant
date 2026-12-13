# Build and Interview Guide

This guide describes the repository as it currently works and gives a reproducible path for rebuilding it from an empty workspace. It also distinguishes current behavior from recommended production improvements.

## 1. Architecture Overview & Design Philosophy

### Data flow

```text
INGESTION
PDF upload
  -> FastAPI POST /ingest
  -> save under data/
  -> pypdf extracts text page by page
  -> RecursiveCharacterTextSplitter creates token-sized chunks
  -> HuggingFace all-MiniLM-L6-v2 embeds chunks
  -> Chroma persists vectors and metadata under chroma/

INFERENCE / QUERY
Question
  -> FastAPI POST /query
  -> HuggingFace embeds the question
  -> Chroma returns top-k chunks and cosine distances
  -> retrieve.py formats numbered source context
  -> generate.py sends context and question to Groq's OpenAI-compatible API
  -> API returns answer and retrieved source records

DECOUPLED CLIENTS
Browser -> Swagger UI (/docs) -> FastAPI
Streamlit (ui/app.py) --HTTP--> FastAPI
```

In Docker Compose, the API is reachable from the host at `localhost:8000`; the UI calls it over the Compose network as `http://api:8000`. Both clients use the same API and therefore share the API container's Chroma collection.

### Why the layers are separate

| Layer | Current responsibility | Why keep it separate |
|---|---|---|
| `app/` | Configuration, vector store, ingestion, retrieval, generation | Core RAG behavior can be imported by the API and evaluation runner without putting business logic in a web handler. |
| `api/` | FastAPI routes, request/response validation, file upload | Gives any client a stable HTTP contract and exposes interactive OpenAPI docs. |
| `ui/` | Streamlit chat and upload experience | The UI calls HTTP instead of importing Python internals, so it can be replaced without rewriting RAG logic. |
| `eval/` | Test questions and a simple scoring harness | Evaluation can run against the same retrieval/generation functions without being part of serving code. |

This is a useful production-shaped separation, but it is not a complete production platform: there is no authentication, upload quota, asynchronous ingestion queue, observability stack, or deployment health check yet.

### Current implementation facts worth remembering

- `app/config.py` centralizes paths and model/RAG constants. It reads `GROQ_API_KEY` from the environment with `python-dotenv`.
- `app/vectorstore.py` constructs one persistent Chroma collection called `ocean_technology_data`, using normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings and cosine space.
- `app/ingest.py` extracts text PDFs and chunks each page independently. It uses deterministic SHA-256 IDs derived from source basename, page, and chunk position. **It does not currently use MD5 or hash chunk content.**
- Ingestion looks for legacy records with the same filename and removes matching old records after inserting the new chunks. It fetches collection metadata/documents to find path variants, so this cleanup scans the collection.
- `app/retrieve.py` requests `TOP_K = 3` matches and formats numbered source context. LangChain's `similarity_search_with_score` returns a distance for this Chroma setup: lower is closer (for example, identical vectors score near `0`). The current formatting calls this value “cosine similarity,” which is misleading; treat it as a distance unless you change the code.
- `app/generate.py` uses Groq through the OpenAI Python client. It prompts for context-only answers, `[Source N]` citations, and a fixed refusal sentence. These are prompt instructions, not a guarantee or an independent citation validator.
- `api/main.py` redirects `/` to `/docs`; the API also serves `POST /ingest` and `POST /query`.
- `Dockerfile` currently does **not** pre-cache Hugging Face weights. The first model load may download them at runtime.
- The evaluation file contains 10 answerable and 2 unanswerable questions. `expected_page` is recorded but `eval/evaluate.py` does not use it when scoring.

## 2. Step-by-Step Build & Verification Roadmap

Use Python 3.11 for parity with the current Docker image. Run commands from the repository root unless stated otherwise.

### Phase 1: Environment setup, project scaffolding, and `config.py`

#### Step 1.1 - Create the package layout

**What to build**

Create these directories and package files:

```text
app/
  __init__.py
  config.py
  vectorstore.py
  ingest.py
  retrieve.py
  generate.py
api/
  main.py
ui/
  app.py
eval/
  __init__.py
  test_set.json
  evaluate.py
data/
chroma/
```

**Why**

Python packages make imports explicit (`from app.retrieve import retrieve`). Separating core logic, HTTP, UI, and evaluation keeps each layer replaceable and testable.

**Verify**

```bash
find app api ui eval data chroma -type f -print
```

At this point the directories may be empty; the command verifies the structure exists.

#### Step 1.2 - Create an isolated environment and install dependencies

**What to build**

Use the existing `requirements.txt`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project currently uses an unpinned `requirements.txt`; the same install can resolve different dependency versions later. For repeatable deployments, add a lockfile or pin tested versions.

**Why**

An isolated environment prevents project packages from changing the system Python. Matching Docker's Python 3.11 also reduces “works locally, fails in container” surprises.

**Verify**

```bash
python --version
python -m pip check
```

Expect Python 3.11.x and no dependency conflicts.

#### Step 1.3 - Centralize configuration and keep secrets out of source

**What to build**

`app/config.py` contains:

- `PROJECT_ROOT`, `DATA_DIR`, `CHROMA_DIR`
- `GROQ_API_KEY`, `GROQ_BASE_URL`
- `EMBEDDING_MODEL`, `GENERATION_MODEL`
- `COLLECTION_NAME`, `TEMPERATURE`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`

Copy the safe template and place the real key only in the local `.env`:

```bash
cp .env.example .env
```

Edit `.env` so `GROQ_API_KEY` has your own key. Do not commit `.env`. The root `.gitignore` excludes `.env`, `.venv/`, `chroma/`, and Python cache files.

**Why**

One configuration module avoids scattered magic numbers. Environment variables keep deployment-specific secrets out of code. The `.env.example` file should contain placeholders only.

**Verify**

```bash
python -c "from app.config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, DATA_DIR, CHROMA_DIR; print(CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, DATA_DIR, CHROMA_DIR)"
```

Expected values include chunk size `110`, overlap `10`, and top-k `3`.

### Phase 2: Shared vector store and idempotent PDF ingestion

#### Step 2.1 - Initialize the shared vector store

**What to build**

In `app/vectorstore.py`, create a `HuggingFaceEmbeddings` instance with `normalize_embeddings=True`, then a `Chroma` instance with:

- collection name from `COLLECTION_NAME`
- `persist_directory=str(CHROMA_DIR)`
- collection metadata `{"hnsw:space": "cosine"}`

**Why**

Every part of the application imports the same vector-store configuration. Local persistence is simple for a single-machine project and lets the API reuse indexed vectors after restart.

**Verify**

```bash
python -c 'from app.vectorstore import vectorstore; print(vectorstore.get(limit=1)["ids"])'
```

On a new database this should print an empty list. The first import may download/load the embedding model; see Phase 7 for optional image pre-caching.

#### Step 2.2 - Parse PDFs and preserve page metadata

**What to build**

In `app/ingest.py`, `read_pdf_file(filename)` uses `pypdf.PdfReader`, extracts text from every page, and creates LangChain `Document` objects with:

- `source`: `Path(filename).name`
- `page`: 1-based PDF page index

**Why**

Page metadata enables source attribution. Basename metadata makes citations stable across local paths and container paths such as `/Users/.../data/file.pdf` and `/app/data/file.pdf`.

**Verify**

With an existing sample PDF:

```bash
python -c 'from app.ingest import read_pdf_file; docs = read_pdf_file("data/Ocean Engineering.pdf"); print(len(docs), docs[0].metadata, docs[0].page_content[:200])'
```

This handles text-based PDFs only. A scan with no text layer needs OCR; PDF tables may extract in a reading order that does not preserve their row/column relationships.

#### Step 2.3 - Split pages into chunks

**What to build**

`ingest_pdf()` creates `RecursiveCharacterTextSplitter.from_tiktoken_encoder` with `CHUNK_SIZE = 110` and `CHUNK_OVERLAP = 10`, then calls `split_documents`.

**Why**

Recursive splitting prefers natural separators while the tokenizer helps constrain chunk length. A small overlap preserves some context at boundaries. Splitting each page separately makes page citations straightforward, but can split a thought that spans pages.

**Verify**

```bash
python -c 'from app.ingest import read_pdf_file; from langchain_text_splitters import RecursiveCharacterTextSplitter; from app.config import CHUNK_SIZE, CHUNK_OVERLAP; docs = read_pdf_file("data/Ocean Engineering.pdf"); chunks = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(docs); print("pages:", len(docs), "chunks:", len(chunks)); print(chunks[0].metadata, chunks[0].page_content[:250])'
```

#### Step 2.4 - Assign stable IDs and safely replace a document's old chunks

**What to build**

`generate_id(docs)` builds each ID from the source basename, page number, and per-page chunk position, then hashes that identity with SHA-256. `ingest_pdf()` retrieves existing records with the same basename, adds the new chunks, then deletes stale matching records.

**Why**

Stable positional IDs make a repeat ingest of the same file update the same records rather than append another copy. Including position allows two identical text chunks at different positions to have distinct IDs. Adding before deleting avoids removing the prior indexed version if insertion fails.

**Important discrepancy**

The requested design notes mention “MD5 deterministic content hashing,” but that is not the current implementation. Content-only IDs caused duplicate-ID errors when identical chunks occurred more than once in a batch. Current IDs are SHA-256 of source/page/position, not MD5 of text. If changing this strategy, retain the uniqueness and re-ingestion properties and test repeated identical chunks.

**Verify**

Run ingestion twice and compare the number of records for that source:

```bash
python -c 'from app.ingest import ingest_pdf; print(ingest_pdf("data/Ocean Engineering.pdf"))'
python -c 'from app.vectorstore import vectorstore; print(len(vectorstore.get(where={"source": "Ocean Engineering.pdf"})["ids"]))'
python -c 'from app.ingest import ingest_pdf; print(ingest_pdf("data/Ocean Engineering.pdf"))'
python -c 'from app.vectorstore import vectorstore; print(len(vectorstore.get(where={"source": "Ocean Engineering.pdf"})["ids"]))'
```

The count should not grow on the second ingestion. For legacy path variants, re-ingest the PDF once with this version of `ingest.py`; it removes matching legacy records for that same filename/content. The legacy cleanup reads the collection's stored metadata/documents, which is acceptable for this small corpus but should be replaced by an indexed document registry for a large corpus.

### Phase 3: Retrieval and grounded generation

#### Step 3.1 - Retrieve top-k chunks and format context

**What to build**

In `app/retrieve.py`, `retrieve(query)` calls `vectorstore.similarity_search_with_score(query, k=TOP_K)`, formats each result with `Source N`, page, score, and chunk text, then joins the passages.

**Why**

The retriever returns both passages and a prompt-ready context. The source labels give the LLM a consistent citation vocabulary and let the API return inspectable evidence.

**Verify**

```bash
python -c 'from app.retrieve import retrieve; docs, context = retrieve("What does the document say about wave energy?"); print([(d.metadata, round(score, 3)) for d, score in docs]); print(context[:1200])'
```

**Score caveat**

The current code calls the returned value “cosine similarity,” but it is a cosine **distance** in this setup: smaller is closer. A minimal Chroma check produced distance `0.0` for an identical vector and `1.0` for an orthogonal vector. Rename the displayed field to `distance` or transform it before calling it a similarity. There is also no score cutoff; Chroma will return its nearest chunks even when all are poor matches.

#### Step 3.2 - Generate a cited answer from retrieved context

**What to build**

In `app/generate.py`, `llm(query, context)` creates an OpenAI client with `GROQ_BASE_URL` and `GROQ_API_KEY`, then calls `client.chat.completions.create` using `GENERATION_MODEL` and `TEMPERATURE`.

The system prompt asks the model to:

- use only supplied passages
- emit the exact refusal sentence when evidence is insufficient
- cite with `[Source N]`
- mention contradictions
- keep answers concise and avoid speculation

**Why**

The OpenAI-compatible client keeps the application interface stable while using Groq-hosted inference. Passing retrieved text makes the answer traceable and limits reliance on model memory.

**Verify**

```bash
python -c 'from app.retrieve import retrieve; from app.generate import llm; q = "What does the document say about wave energy?"; _, context = retrieve(q); print(llm(q, context))'
```

This requires a valid key and a populated Chroma collection. Prompt-only guardrails are not hard guarantees; the application does not independently verify each citation or reject a low-confidence retrieval.

### Phase 4: FastAPI serving layer

#### Step 4.1 - Define HTTP contracts and routes

**What to build**

In `api/main.py`:

- `QueryRequest` validates the JSON request.
- `QueryResponse` returns `answer` and `sources`.
- `IngestResponse` returns saved source path, page count, and chunk count.
- `POST /ingest` saves an uploaded PDF under `DATA_DIR` and calls `ingest_pdf`.
- `POST /query` calls `retrieve` and `llm`.
- `GET /` redirects to `/docs`.

**Why**

Typed request/response models make the HTTP contract discoverable in OpenAPI. Keeping FastAPI as an adapter means another client can use the RAG core without importing Streamlit.

**Verify**

Start the API:

```bash
uvicorn api.main:app --reload
```

In another terminal:

```bash
curl -I http://localhost:8000/
curl -I http://localhost:8000/docs
```

The root should redirect and `/docs` should return successfully. Open `http://localhost:8000/docs` to inspect the generated Swagger UI.

#### Step 4.2 - Exercise ingestion and query over HTTP

**What to build**

Use Swagger's `POST /ingest` file picker or `curl` to upload the file:

```bash
curl -X POST http://localhost:8000/ingest \
  -H 'accept: application/json' \
  -F 'file=@data/Ocean Engineering.pdf;type=application/pdf'
```

Then query:

```bash
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What wave-power density does the review report?"}'
```

**Why**

Testing the API boundary verifies upload parsing, response models, persistence, retrieval, and generation together rather than only testing internal functions.

**Verify**

Expect a JSON ingestion response with `pages` and `chunks`, followed by a query response with `answer` and `sources`. A `500` means inspect the Uvicorn traceback; Swagger's generic response body omits the root exception.

**Production notes**

The current routes are declared `async`, but PDF parsing, embedding, retrieval, and LLM calls are synchronous operations. Large uploads and slow provider calls can block the event loop. There is no authentication, upload-size limit, file-type validation beyond Swagger's hint, or background job queue.

### Phase 5: Evaluation harness

#### Step 5.1 - Write answerable and unanswerable cases

**What to build**

`eval/test_set.json` stores 10 document-grounded questions and 2 unanswerable questions. Each item has:

- `question`
- `expected_terms`
- `expected_page`
- `unanswerable`

**Why**

An explicit test set makes retrieval and refusal behavior measurable and repeatable. Keeping unanswerable questions tests whether the system can decline when the indexed text lacks the requested fact.

**Verify**

```bash
python -m json.tool eval/test_set.json
```

Check that answerable cases use terms actually present in the PDFs and that each unanswerable question is genuinely absent from the corpus.

#### Step 5.2 - Run the harness and understand its limits

**What to build**

`eval/evaluate.py` loops over the JSON, calls the same `retrieve()` and `llm()` functions as the API, then reports:

- retrieval hit rate: at least one expected term appears in retrieved text
- citation compliance: answer contains a `[Source ` marker
- refusal compliance: unanswerable answer contains the exact refusal string

**Why**

This is a fast end-to-end smoke evaluation and catches gross failures in retrieval, citations, and refusal behavior.

**Verify**

First ingest the PDFs and configure `.env`, then run:

```bash
python -m eval.evaluate
```

The script sends one generation request per test item, so it requires provider access and may be rate-limited.

**What this evaluation does not prove**

- `expected_page` is not used by the current evaluator.
- Retrieval hit checks only whether any expected term occurs; it does not calculate precision, recall, or ranking quality.
- The retrieval denominator is all questions, including unanswerable items.
- Citation compliance checks only for the presence of a citation marker, not that the cited source supports the claim.
- Refusal compliance uses exact-string matching.

For a stronger evaluation, add expected source/page checks, hit-rate-at-k and MRR, citation support review, and a small human-reviewed answer-quality set.

### Phase 6: Decoupled Streamlit client

#### Step 6.1 - Build the HTTP-only UI

**What to build**

`ui/app.py` uses `requests` to call:

- `POST {API_URL}/ingest` for uploaded files
- `POST {API_URL}/query` for chat questions

It displays answer text, keeps conversation messages in Streamlit session state, and exposes retrieved chunks in an expander. It defaults `API_URL` to `http://localhost:8000`.

**Why**

The UI is a client, not the RAG runtime. It can be replaced with another frontend without changing retrieval, embedding, or generation code.

**Verify**

Keep the API running, then start:

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501`, upload a PDF, click **Ingest**, then ask a question. If port 8501 is occupied, use `streamlit run ui/app.py --server.port 8502`.

### Phase 7: Containerization and Docker Compose

#### Step 7.1 - Build the API and UI image

**What to build**

The current `Dockerfile` uses `python:3.11-slim`, installs `requirements.txt`, copies the project into `/app`, and sets `WORKDIR /app`.

**Why**

A container packages the same Python dependencies and source code for the API and UI. A slim base reduces image size compared with a full OS image.

**Verify**

```bash
docker build -t ocean-rag .
```

#### Step 7.2 - Connect services and persist data

**What to build**

`docker-compose.yml` defines:

- `api`: Uvicorn on container port 8000, host port 8000, `.env`, and bind mounts `./chroma:/app/chroma` and `./data:/app/data`
- `ui`: Streamlit on container port 8501, host port 8501, and `API_URL: http://api:8000`
- `depends_on: api` for startup ordering

**Why**

Compose DNS lets the UI use the service name `api` instead of a changing container IP. Bind mounts keep documents and the Chroma database on the host when containers are recreated.

The root `.dockerignore` excludes `.env`, `.venv/`, `data/`, and `chroma/` from the build context. This is important because the current Dockerfile uses `COPY . .`; without ignore rules, local secrets and large runtime files could be copied into the image.

**Verify**

Create `.env` from the example, enter your key, and start both services:

```bash
docker compose config
docker compose up --build
```

Open `http://localhost:8000/docs` and `http://localhost:8501`. Use `docker compose logs -f api` to inspect ingestion or query errors.

`docker compose down` stops and removes containers but does not erase the bind-mounted host folders. If `./chroma` is intentionally replaced, the new database is empty and PDFs must be ingested again; startup does not auto-index `data/`. `depends_on` also does not wait for the API to become healthy; add a healthcheck for reliable orchestration.

#### Step 7.3 - Optional: pre-cache the Hugging Face embedding model

**What to build**

This is **not present in the current Dockerfile**. To download `all-MiniLM-L6-v2` during image build, add after installing requirements:

```dockerfile
ENV HF_HOME=/opt/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

**Why**

Pre-caching avoids a first-start model download and makes container startup less dependent on runtime network access. The trade-off is a larger image and a network-dependent build.

**Verify**

```bash
docker compose build --no-cache api
docker compose up api
```

Check build output for model download and API startup logs for successful loading. In a production image, consider pinning the model revision and using an offline setting to verify that runtime does not need to fetch it.

## 3. Technical Trade-Offs & Strategy Comparisons

| Dimension | Current choice | Alternatives | Interview defense and trade-off |
|---|---|---|---|
| Chunking | `RecursiveCharacterTextSplitter.from_tiktoken_encoder`, 110 tokens with 10-token overlap, split page by page | Semantic chunking; parent-document retrieval; larger/smaller fixed chunks | Small chunks are cheap to embed and often precise, and page boundaries preserve citations. They can lose context and split tables. Semantic chunking may improve coherence but costs more preprocessing and tuning. Parent-child retrieval keeps small search units while returning larger context, at added storage and implementation complexity. The 110/10 values are starting points, not empirically proven optima. |
| Embeddings | Local `sentence-transformers/all-MiniLM-L6-v2`, normalized; 384-dimensional vectors | OpenAI `text-embedding-3-small`; larger BGE models | Local inference has no per-request embedding API bill and gives data-local embeddings, but uses CPU/RAM and may be less capable on specialized or multilingual retrieval. OpenAI embeddings move compute to a provider and add network/API cost. Larger BGE models may improve retrieval but increase latency, memory, or hosting cost. Choose by measured retrieval quality on the actual question set. |
| Vector database | Embedded/persistent Chroma in `./chroma` | Server Chroma, Qdrant, pgvector, Pinecone | Embedded Chroma is easy to run and has no separate service to operate. It is suitable for a local single-instance demo, not a high-availability multi-writer system. Server or managed stores improve concurrent access, scaling, backups, access control, and operations at the cost of infrastructure and/or service fees. |
| Chunk IDs / deduplication | SHA-256 of source basename + page + per-page chunk position | MD5 content hash; random UUID; content hash plus metadata | Current IDs are stable for re-ingesting the same file at the same chunk positions and do not collapse identical text at different positions. A content-only MD5 can deduplicate exact text but loses distinct provenance and can produce duplicate IDs within a batch. UUIDs avoid collisions but make retries append duplicates unless a separate replacement key is maintained. MD5 is not a security primitive; use SHA-256 for identity hashes. |
| LLM inference | Groq-hosted `openai/gpt-oss-20b` via the OpenAI-compatible client | Local Ollama; proprietary frontier APIs | Hosted inference avoids local GPU operations and can be fast, but depends on network/provider availability and sends prompt context to a provider. Ollama can keep data local and avoid per-token fees but needs hardware and model serving. Frontier APIs may improve difficult reasoning at higher cost and latency. Benchmark quality, latency, privacy, and rate limits on representative questions. |
| Serving/UI | FastAPI API plus a Streamlit HTTP client | One monolithic Streamlit script | FastAPI provides stable contracts, validation, Swagger, and a reusable backend. Streamlit enables rapid UI iteration. The split adds a service boundary and network failure modes, but reflects how a frontend and backend are often deployed separately. A monolith is simpler for a one-user demo but couples UI behavior to RAG internals. |

### Accuracy, latency, cost, and complexity summary

- **Accuracy:** Best improved by domain-specific evaluation, source-aware retrieval, query coverage, reranking, and a tuned chunk strategy; model size alone does not ensure grounded answers.
- **Latency:** Local embedding adds startup and per-query CPU work. Groq adds network time. The current route does not cache repeated query embeddings or answers.
- **Cost:** Local embeddings avoid a hosted embedding bill; Groq generation still has provider cost/limits. Chroma avoids managed-database fees but shifts operational responsibility to the host.
- **Complexity:** The present stack favors a short learning curve and one-machine persistence. Queues, OCR, reranking, auth, health checks, and managed storage should be introduced when requirements justify them.

## 4. Likely Technical Interview Questions & Strong Answers

### 1. How do you handle PDFs with tables or scanned images?

**Answer points**

- `read_pdf_file()` currently uses `pypdf` text extraction only; it does not run OCR or layout/table reconstruction.
- Scanned pages can produce empty text, and tables may be flattened into a misleading sequence.
- I would detect low-text pages, route those through OCR, and use a layout-aware parser for tables; I would preserve page/table metadata.
- I would add a fixture PDF with tables and scans and verify both extraction quality and retrieval before deploying the parser.

### 2. What happens when a user asks an out-of-domain question?

**Answer points**

- The retriever always asks Chroma for three nearest chunks; there is no calibrated distance threshold or domain classifier.
- The generation prompt asks the model to use only retrieved context and return an exact refusal if it is insufficient.
- That is a useful baseline, but prompt instructions alone do not guarantee abstention; poor nearest neighbors can still look relevant.
- I would tune a distance/relevance threshold on answerable and unanswerable examples and verify abstentions with a refusal metric.

### 3. How would you scale this if the corpus grew 100x?

**Answer points**

- I would measure ingestion time, query latency, collection size, and concurrent query load before changing infrastructure.
- The current ingest path scans existing metadata/documents to clean legacy source-path variants; I would replace that scan with a source/document registry or an indexed metadata filter.
- I would batch embedding, move ingestion to a background queue, and consider server Qdrant or pgvector with backups and access controls.
- I would add pagination/filters, health checks, resource limits, and load tests; a bigger database alone does not fix bad chunking or retrieval quality.

### 4. How did you choose 110 tokens and 10 tokens of overlap?

**Answer points**

- They are initial values in `app/config.py`, not the outcome of a completed parameter sweep.
- Small chunks reduce irrelevant context and keep retrieval focused; overlap protects phrases near boundaries.
- I would test multiple sizes and overlaps against the labeled questions using hit-rate-at-k, MRR, citation support, and answer quality.
- I would inspect failures by document type; page-based splitting can still break cross-page arguments and tables.

### 5. How do you prevent duplicate ingestion?

**Answer points**

- Current IDs are SHA-256 hashes of normalized source basename, page number, and chunk position, so identical file re-ingestion reuses IDs.
- Identical text at different positions remains distinct, preserving source and page provenance.
- The code adds new chunks before deleting stale matching records, so an insertion failure does not first erase the previous set.
- This is not content-addressable deduplication: replacing a file while keeping the same name treats the indexed source as the same document. For robust versioning I would store a file fingerprint and explicitly define replace/version semantics.

### 6. Why use a local 384-dimensional embedding model?

**Answer points**

- `all-MiniLM-L6-v2` is small enough for a lightweight CPU-oriented demo and keeps embedding calls local.
- It has no per-request embedding API charge, but still consumes CPU/RAM and its domain retrieval quality must be measured.
- I would compare it with a hosted embedding model and a larger BGE model using the same fixed query set and report retrieval quality, latency, and cost.
- Embedding changes require re-embedding the corpus; query and document vectors must use the same model/version.

### 7. How do you stop hallucinations and ensure citations are correct?

**Answer points**

- `generate.py` provides retrieved passages and instructs the model to use only them, cite `[Source N]`, and use an exact refusal when evidence is missing.
- This is a prompt-level guardrail, not proof that each claim follows from the cited passage.
- The current evaluation counts a citation marker, not citation correctness; retrieval has no confidence threshold.
- I would preserve source IDs in structured context, validate citations against retrieved IDs, add claim-support evaluation, and abstain for low-confidence retrieval.

### 8. What does the current evaluation prove, and what does it miss?

**Answer points**

- It exercises retrieval and generation end to end on 12 fixed questions and checks expected terms, citation marker presence, and exact refusal text.
- It does not use `expected_page`, does not validate citation-to-source alignment, and its hit metric counts any expected term.
- The denominator includes unanswerable questions, and an empty expected-term list can never create a hit.
- I would add source/page assertions, hit-rate-at-k and MRR, answerable/unanswerable slices, human-reviewed faithfulness, and regression tracking.

### 9. Why use both FastAPI and Streamlit?

**Answer points**

- FastAPI owns upload/query contracts and exposes OpenAPI/Swagger at `/docs`.
- Streamlit is a thin client that calls the API over HTTP using `API_URL`; it does not import the RAG modules.
- This separation makes the backend reusable by a different web/mobile client and makes UI/backend tests independent.
- For a tiny one-user proof of concept, a single Streamlit script would be simpler; the API boundary is chosen here to practice deployable service design.

### 10. What would you change before calling this production-ready?

**Answer points**

- Add authentication/authorization, upload size/type checks, safe filenames, rate limits, and secret management.
- Move blocking parsing/embedding/provider work out of async request handlers; use background jobs for larger ingestion.
- Add health/readiness checks, structured logs, metrics/tracing, retries/timeouts, and backup/restore procedures for Chroma.
- Pin dependencies and model revisions, pre-cache or explicitly manage model artifacts, and run evaluation/load tests in CI.
- Revisit score semantics: the current `score` is a cosine distance but is displayed as cosine similarity.

## Appendix: Current Project Commands

Local API and Swagger:

```bash
source .venv/bin/activate
uvicorn api.main:app --reload
```

Local Streamlit client:

```bash
streamlit run ui/app.py
```

Docker API only:

```bash
docker compose up --build api
```

Full Compose stack:

```bash
docker compose up --build
```

API logs:

```bash
docker compose logs -f api
```

Remember: a new/cleared `chroma/` directory starts empty. The files under `data/` are not automatically ingested; upload them through `POST /ingest` before querying.

## Appendix: Copy-Paste File Listings

These listings correspond to the current project files. Create each file at the path shown and paste its block. `app/__init__.py` and `eval/__init__.py` are intentionally empty package markers. Do not copy a real API key into this guide or into `.env.example`; put it only in your ignored local `.env`.

### Phase 1 - Configuration

#### `requirements.txt`

```text
langchain
pypdf
langchain-text-splitters
tiktoken
langchain-huggingface
langchain-chroma
sentence-transformers
openai
python-dotenv
fastapi
uvicorn
python-multipart
streamlit
requests
```

#### `app/config.py`

```python
import os
from pathlib import Path

import dotenv


dotenv.load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL = "openai/gpt-oss-20b"
COLLECTION_NAME = "ocean_technology_data"
TEMPERATURE = 0.5
CHUNK_SIZE = 110
CHUNK_OVERLAP = 10
TOP_K = 3
```

#### `.env.example`

```dotenv
GROQ_API_KEY=replace_with_your_groq_api_key
API_URL=http://localhost:8000
```

Copy this file to `.env`, then replace the placeholder locally. Never paste the real key into source control.

### Phase 2 - Vector store and ingestion

#### `app/vectorstore.py`

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)


model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=model,
    persist_directory=str(CHROMA_DIR),
    collection_metadata={"hnsw:space": "cosine"},
)
```

#### `app/ingest.py`

```python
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
```

### Phase 3 - Retrieval and generation

#### `app/retrieve.py`

```python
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
```

The displayed score label above is the current code; as noted earlier, the value is a cosine distance (lower is closer), not a similarity.

#### `app/generate.py`

```python
from openai import OpenAI

from app.config import (
    GENERATION_MODEL,
    GROQ_API_KEY,
    GROQ_BASE_URL,
    TEMPERATURE,
)


client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url=GROQ_BASE_URL,
)


def llm(query: str, context: str) -> str:
    system_prompt = f"""You are an ocean technology information assistant. Answer the user's question using ONLY
    the provided source documents below.

      Rules you must follow:
      1. Base your answer ONLY on the provided sources — do not use outside knowledge
      2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer this question."
      3. Cite sources using [Source N] notation whenever you use information from them
      4. If sources contradict each other, mention the contradiction
      5. Be concise — answer in 3-5 sentences unless the question requires more detail
      6. Never speculate or make assumptions beyond what the sources say

      Sources:
      {context}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        temperature=TEMPERATURE,
        messages=messages,
    )

    return response.choices[0].message.content
```

### Phase 4 - FastAPI

#### `api/main.py`

```python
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
```

### Phase 5 - Evaluation

#### `eval/test_set.json`

```json
[
  {
    "question": "According to the review, what wave-power density does the ocean offer, and how does the availability of wave power compare with wind and solar?",
    "expected_terms": ["2–3 kW/m2", "90% of the time", "20%–30%"],
    "expected_page": 2,
    "unanswerable": false
  },
  {
    "question": "How much does the article estimate it costs to build an OpenCTD, and what commercial CTD price does it compare against?",
    "expected_terms": ["US$600", "US$5,000"],
    "expected_page": 2,
    "unanswerable": false
  },
  {
    "question": "Which open-source underwater vehicles are named as examples, and how can marine scientists use them?",
    "expected_terms": ["Aruna", "LoCO", "tailored to their research needs"],
    "expected_page": 3,
    "unanswerable": false
  },
  {
    "question": "What is a point absorber, and from which directions can it absorb wave energy?",
    "expected_terms": ["small compared to a typical wavelength", "all directions"],
    "expected_page": 3,
    "unanswerable": false
  },
  {
    "question": "How does an oscillating water column wave device convert wave motion into electricity?",
    "expected_terms": ["air pocket", "high-velocity air", "turbine"],
    "expected_page": 4,
    "unanswerable": false
  },
  {
    "question": "How do tidal or open-ocean current energy devices differ from tidal barrages in how they are installed?",
    "expected_terms": ["flowing water stream", "do not require a dam", "impoundment"],
    "expected_page": 5,
    "unanswerable": false
  },
  {
    "question": "How do the typical capacities of offshore wind turbines compare with land-based turbines in the overview?",
    "expected_terms": ["3 MW and 5 MW", "1.5 MW to 3.0 MW"],
    "expected_page": 7,
    "unanswerable": false
  },
  {
    "question": "Why does the overview identify capital cost as a primary barrier to ocean thermal energy conversion (OTEC)?",
    "expected_terms": ["capital cost", "low-energy density", "large amounts of ocean water"],
    "expected_page": 10,
    "unanswerable": false
  },
  {
    "question": "What capacity was the Tofte osmotic power plant designed for, and at what capacity was it initially operating?",
    "expected_terms": ["10 kW", "2–4 kW"],
    "expected_page": 11,
    "unanswerable": false
  },
  {
    "question": "What do the AusOcean Rig and Maker Buoy provide for coastal ocean research?",
    "expected_terms": ["long-duration", "real-time data acquisition", "wide variety of sensors"],
    "expected_page": 3,
    "unanswerable": false
  },
  {
    "question": "What was the Tofte osmotic power plant's measured electricity production in 2024?",
    "expected_terms": [],
    "expected_page": null,
    "unanswerable": true
  },
  {
    "question": "What maximum deployment depth did the Aruna ROV reach during its field trials?",
    "expected_terms": [],
    "expected_page": null,
    "unanswerable": true
  }
]
```

#### `eval/evaluate.py`

```python
import json
from pathlib import Path

from app.generate import llm
from app.retrieve import retrieve


REFUSAL = (
    "I don't have enough information to answer "
    "this question."
)


def main() -> None:
    test_path = Path(__file__).with_name("test_set.json")
    test_set = json.loads(test_path.read_text())

    retrieval_hits = 0
    citation_hits = 0
    refusal_hits = 0

    for item in test_set:
        retrieved, context = retrieve(item["question"])
        answer = llm(item["question"], context)

        retrieved_text = " ".join(
            doc.page_content.lower()
            for doc, _ in retrieved
        )
        if any(
            term.lower() in retrieved_text
            for term in item["expected_terms"]
        ):
            retrieval_hits += 1

        if item["expected_terms"] and "[Source " in answer:
            citation_hits += 1
        if item["unanswerable"] and REFUSAL in answer:
            refusal_hits += 1

    total = len(test_set)
    answerable = sum(not item["unanswerable"] for item in test_set)
    unanswerable = sum(item["unanswerable"] for item in test_set)

    print(f"Retrieval hit rate: {retrieval_hits}/{total}")
    print(f"Citation compliance: {citation_hits}/{answerable}")
    print(f"Unanswerable refusal compliance: {refusal_hits}/{unanswerable}")


if __name__ == "__main__":
    main()
```

### Phase 6 - Streamlit client

#### `ui/app.py`

```python
import os

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Ocean Technology Assistant", page_icon="🌊")
st.title("RAG Ocean Technology Assistant")

with st.sidebar:
    st.header("Ingest PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded_file and st.button("Ingest"):
        response = requests.post(
            f"{API_URL}/ingest",
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            timeout=120,
        )
        if response.ok:
            st.success(response.json())
        else:
            st.error(f"Ingestion failed: {response.text}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a question")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = requests.post(
            f"{API_URL}/query",
            json={"query": prompt},
            timeout=120,
        )
        if response.ok:
            data = response.json()
            st.markdown(data["answer"])
            st.session_state.messages.append(
                {"role": "assistant", "content": data["answer"]}
            )
            with st.expander("Retrieved sources"):
                for i, source in enumerate(data["sources"], start=1):
                    st.write(
                        f"Source {i} | page {source['page']} | "
                        f"score {source['score']:.3f}"
                    )
                    st.write(source["content"])
        else:
            error = f"Query failed: {response.text}"
            st.error(error)
            st.session_state.messages.append(
                {"role": "assistant", "content": error}
            )
```

### Phase 7 - Container and Compose files

#### `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
```

This is the current file. The optional Hugging Face model pre-cache commands from Phase 7.3 can be added after `pip install`.

#### `docker-compose.yml`

```yaml
services:
  api:
    build: .
    command: uvicorn api.main:app --host 0.0.0.0 --port 8000
    ports:
      - "8000:8000"
    env_file:
      - .env
    volumes:
      - ./chroma:/app/chroma
      - ./data:/app/data

  ui:
    build: .
    command: streamlit run ui/app.py --server.address 0.0.0.0 --server.port 8501
    ports:
      - "8501:8501"
    environment:
      API_URL: http://api:8000
    depends_on:
      - api
```

#### Ignore files

`.gitignore`:

```gitignore
.env
.venv/
__pycache__/
**/__pycache__/
*.py[cod]
chroma/
```

`.dockerignore`:

```dockerignore
.env
.venv/
__pycache__/
**/__pycache__/
*.py[cod]
chroma/
data/
```
