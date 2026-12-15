# RAG Ocean Tech Assistant

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-2ea44f?style=for-the-badge)](http://alb-churn-1251279155.us-east-2.elb.amazonaws.com:8501)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![GitHub Actions](https://github.com/Aroh-Francis/RAG---Ocean-Tech-Assistant/actions/workflows/ci_pipeline.yml/badge.svg?branch=main)](https://github.com/Aroh-Francis/RAG---Ocean-Tech-Assistant/actions/workflows/ci_pipeline.yml)
[![AWS ECS Fargate](https://img.shields.io/badge/AWS-ECS%20%7C%20Fargate-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com/fargate/)

An end-to-end, document-grounded assistant for ocean technology material. Upload a text-based PDF, index its pages in a persistent Chroma vector store, and ask questions through a Streamlit chat UI. A FastAPI backend retrieves relevant passages and sends them as context to a Groq-hosted language model, returning an answer alongside the retrieved sources.

The project separates ingestion, retrieval, generation, API, and UI concerns; packages the API and UI as two Compose services using one Docker image; and publishes that image to GHCR from GitHub Actions. The project deployment context also includes AWS ECS on AWS Fargate. AWS resource definitions and an automated AWS deploy step are not present in this repository.

**Live demo:** [RAG Ocean Tech Assistant](http://alb-churn-1251279155.us-east-2.elb.amazonaws.com:8501)

## System & Deployment Architecture

### RAG request and ingestion flow

```mermaid
flowchart LR
    PDF[PDF upload] --> UI[Streamlit UI<br/>:8501]
    UI -->|HTTP| API[FastAPI + Uvicorn<br/>:8000]
    API -->|POST /ingest| READ[Extract PDF pages<br/>pypdf]
    READ --> SPLIT[Split pages<br/>110-token chunks<br/>10-token overlap]
    SPLIT --> EMBED[Sentence Transformers<br/>all-MiniLM-L6-v2]
    EMBED --> STORE[(Chroma<br/>cosine similarity)]
    STORE --- VOL[(Persistent ./chroma mount)]
    API -->|POST /query| QEMBED[Embed question]
    QEMBED --> SEARCH[Retrieve top 3 chunks]
    SEARCH --> STORE
    SEARCH --> CONTEXT[Source passages as context]
    CONTEXT --> LLM[Groq API<br/>openai/gpt-oss-20b]
    LLM --> API
    API -->|Answer + source metadata| UI
```

Ingestion also saves uploaded PDFs under `data/`. The API service bind-mounts both `./data` and `./chroma` from the host, so those files and the local vector index persist when containers are recreated. The model prompt requests source citations and an abstention when the retrieved context is insufficient.

### Image build and deployment flow

```mermaid
flowchart LR
    REPO[GitHub repository: push to main] --> ACTIONS[GitHub Actions: Docker Buildx]
    ACTIONS -->|Build and push| GHCR[GHCR: latest and commit-SHA tags]
    GHCR -.->|Image used by AWS deployment| ECS[AWS ECS on Fargate]
```

The checked-in workflow builds and publishes the image; it does not deploy to AWS. ECS/Fargate is the deployment target provided as project context. Task definitions, service topology, AWS region, networking, load balancing, and live endpoint are not defined here and are intentionally not inferred.

## Tech Stack

| Area | Technologies |
|---|---|
| RAG and document processing | LangChain, `pypdf`, `langchain-text-splitters`, `tiktoken` |
| Embeddings and vector store | Hugging Face Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`), Chroma (`langchain-chroma`) |
| LLM integration | Groq OpenAI-compatible API, OpenAI Python client, `openai/gpt-oss-20b` |
| Backend and UI | FastAPI, Uvicorn, Pydantic, Streamlit, Requests |
| Containers | Docker, Docker Compose, `python:3.11-slim` |
| CI and registry | GitHub Actions, Docker Buildx, GitHub Container Registry (GHCR) |
| Cloud runtime | AWS ECS with AWS Fargate (deployment context; infrastructure configuration is not checked in) |

## Multi-Container Breakdown

Compose runs two services from the same GHCR image, with a different process command for each. It uses Compose's default network; the UI reaches the API by the service name `api`.

| Service | Role | Host → container port | Configuration and storage |
|---|---|---:|---|
| `api` | FastAPI application served by Uvicorn; handles PDF ingestion and RAG queries | `8000:8000` | Loads `.env`; bind-mounts `./data:/app/data` and `./chroma:/app/chroma` |
| `ui` | Streamlit PDF upload and chat interface | `8501:8501` | Sets `API_URL=http://api:8000`; depends on `api` |

Both services specify `linux/amd64` and use `ghcr.io/aroh-francis/rag-ocean-tech-assistant:latest` with `pull_policy: missing`. There are no named volumes or custom networks defined in the Compose file.

## RAG Workflow and API

1. **Ingest:** `POST /ingest` accepts a text-extractable PDF, extracts text page by page with `pypdf`, then splits it with `RecursiveCharacterTextSplitter` using the `tiktoken` encoder, 110-token chunks, and 10-token overlap.
2. **Embed and store:** `sentence-transformers/all-MiniLM-L6-v2` creates normalized embeddings. Chroma stores the chunks in the `ocean_technology_data` collection using cosine distance and persists its data under `chroma/`.
3. **Retrieve:** `POST /query` embeds the question and retrieves the top three chunks.
4. **Generate:** The backend sends the retrieved context and question to `openai/gpt-oss-20b` through Groq's OpenAI-compatible endpoint. The prompt requests concise, source-cited answers and a fixed abstention when the context is insufficient.
5. **Present:** The API returns the answer and source metadata; Streamlit displays the answer and retrieved passages, including page and score.

API documentation is available at `/docs` when the backend is running. The repository also includes an eight-question evaluation set and a simple script for retrieval-hit, citation-marker, and refusal checks; these are not part of the CI workflow.

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci_pipeline.yml   # GHCR image publishing workflow
├── api/
│   └── main.py               # FastAPI routes and request/response models
├── app/
│   ├── config.py             # Models, paths, and RAG settings
│   ├── generate.py           # Groq/OpenAI-compatible generation
│   ├── ingest.py             # PDF extraction, chunking, and indexing
│   ├── retrieve.py           # Similarity retrieval and context assembly
│   └── vectorstore.py        # Embedding model and Chroma setup
├── data/                     # PDF inputs; mounted into the API container
├── eval/
│   ├── evaluate.py           # Basic RAG evaluation runner
│   └── test_set.json         # Eight example evaluation questions
├── ui/
│   └── app.py                # Streamlit client
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

`chroma/` is the local persistent vector-store directory mounted by Compose and ignored by Git. It is created or populated at runtime; it is not application source.

## Local Development Setup

### Prerequisites

- Docker Engine with the Docker Compose plugin
- A Groq API key
- Access to the GHCR package if it is private

### Start with Docker Compose

```bash
git clone https://github.com/Aroh-Francis/RAG---Ocean-Tech-Assistant.git
cd RAG---Ocean-Tech-Assistant
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env` to your own key. Do not commit `.env`; it is excluded by `.gitignore`. `.env.example` also includes `API_URL=http://localhost:8000` for running the UI outside Compose. Compose overrides the UI's value with `http://api:8000` so it can reach the backend over the Compose network.

The checked-in Compose file references a GHCR image and does **not** define a `build:` context. To build the current source locally and use it with the Compose services, build and tag the shared image first:

```bash
docker build --platform linux/amd64 \
  -t ghcr.io/aroh-francis/rag-ocean-tech-assistant:latest .
docker compose up --build
```

Because there is no Compose `build:` configuration, `--build` alone does not build the Dockerfile. If you prefer the published image, omit the `docker build` command; `pull_policy: missing` lets Compose pull the referenced image when it is not already available locally. Sign in to GHCR first if package access requires it.

Open:

- Streamlit UI: [http://localhost:8501](http://localhost:8501)
- FastAPI Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)

Stop the containers with `docker compose down`. The host `data/` and `chroma/` bind-mounted directories remain in place.

### Run the evaluation script

With dependencies installed and the required environment configured:

```bash
python -m eval.evaluate
```

This calls the same retrieval and generation functions used by the API and reports basic counts for retrieval hits, citation markers, and unanswerable-question refusals.

## CI/CD & AWS ECS Deployment

The workflow in [`.github/workflows/ci_pipeline.yml`](.github/workflows/ci_pipeline.yml) runs on pushes to `main`. It checks out the repository, sets up Docker Buildx, authenticates to GHCR using `GITHUB_TOKEN`, and builds the root [`Dockerfile`](Dockerfile). The workflow publishes one shared image with:

- `latest`
- A commit-SHA tag generated by `docker/metadata-action`

The workflow grants read access to repository contents and write access to packages. It contains no test job and no AWS credentials, ECS task-definition update, or deployment action.

The project deployment context is AWS ECS using AWS Fargate, which runs containers without managing the underlying server instances. Configure the ECS task/service to use the published GHCR image and provide runtime settings such as `GROQ_API_KEY` through the deployment environment. The exact AWS resource names are not stored in this repository; use the actual values in place of `[AWS_REGION]`, `[ECS_CLUSTER_NAME]`, and `[ECS_SERVICE_NAME]` where applicable. No ECS topology or routing configuration is documented here because none is checked in.

## Configuration Reference

| Variable | Purpose | Source |
|---|---|---|
| `GROQ_API_KEY` | Credentials for Groq-hosted chat completions | `.env` for Compose; provide securely in a cloud runtime |
| `API_URL` | Backend base URL used by the Streamlit client | Defaults to `http://localhost:8000`; Compose sets `http://api:8000` |

The model names, chunking settings, Chroma collection, and storage paths are defined in [`app/config.py`](app/config.py), not environment variables.
