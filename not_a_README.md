# RAG Ocean Technology Assistant

This project reproduces the parent `RAG.py` as a modular FastAPI and Streamlit application. It uses text-based PDFs, page documents, 110-token chunks with 10-token overlap, MiniLM-L6-v2 embeddings, Chroma cosine search, and a Groq-hosted OpenAI-compatible chat model.

The UI is an ocean-technology-oriented placeholder. Replace the placeholder PDFs and evaluation questions after choosing a Google Scholar source.

## Project structure

- `app/`: PDF ingestion, retrieval, generation, configuration, and Chroma setup
- `api/`: FastAPI application and Swagger UI
- `ui/`: lightweight Streamlit HTTP client
- `eval/`: placeholder test set and simple evaluation script
- `data/`: uploaded or local PDF files

## Setup

```bash
cd rag-ocean-tech-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`.

## Run locally

Terminal 1:

```bash
uvicorn api.main:app --reload
```

Open FastAPI Swagger at `http://localhost:8000/docs`.

Terminal 2:

```bash
streamlit run ui/app.py
```

Open Streamlit at `http://localhost:8501`.

## Docker

Run these commands from the project directory. Create `.env` from the example only if it does not already exist, then add your `GROQ_API_KEY`:

```bash
if [ ! -f .env ]; then
  cp .env.example .env
fi
```

Build the image and start both services the first time:

```bash
docker compose up --build -d
```

For later runs, if the containers still exist but are stopped:

```bash
docker compose start
```

You do not need to specify container names or ports with these commands. Compose reads the service names, startup commands, and port mappings from `docker-compose.yml`.

Use `docker compose stop` to stop the services without removing their containers. If you have removed them with `docker compose down`, run `docker compose up -d` to recreate and start them; add `--build` when you need to rebuild the image.

- API and Swagger: `http://localhost:8000/docs`
- Streamlit: `http://localhost:8501`

Docker Compose shares `./chroma` and `./data` with the API container.

## Swagger usage

1. Open `POST /ingest`.
2. Upload a text-extractable PDF.
3. Open `POST /query`.
4. Enter a question in the request body.
5. Review the answer and returned source pages/chunks.

## Streamlit usage

1. Upload a PDF in the sidebar.
2. Select **Ingest**.
3. Ask questions in the chat box.
4. Expand **Retrieved sources** to inspect the chunks used.

## Evaluation

Edit `eval/test_set.json` with 10-15 real questions from the selected paper. Replace placeholders with topic-specific questions and terms. Include unanswerable questions.

Run:

```bash
python -m eval.evaluate
```

The script reports:

- retrieval hit rate;
- citation compliance for answerable items;
- refusal compliance for unanswerable items.

This is a simple baseline, not a complete retrieval or generation quality evaluation.
