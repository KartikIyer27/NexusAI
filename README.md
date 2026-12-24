# DOCUMENT-ANALYST

**An agentic document intelligence and Retrieval-Augmented Generation (RAG) assistant.**

DOCUMENT-ANALYST helps users ask questions, summarize documents, compare multiple documents, and extract structured information with source citations. It combines hybrid retrieval, LangGraph workflows, and a persistent PostgreSQL database.

## Features

- Upload PDF, TXT, and Markdown documents.
- Ask document-grounded questions and contextual follow-ups.
- Generate suggested questions and document summaries.
- Compare 2–5 documents and extract structured information as JSON.
- Route requests through specialized LangGraph nodes.
- Validate citation references and conditionally retry QA with broader retrieval.
- Persist single-document conversations and evaluate retrieval performance.

## Architecture

```mermaid
flowchart TD
    U[Streamlit UI] --> API[FastAPI]
    API --> ING[Document ingestion]
    ING --> EMB[Chunking and embeddings]
    EMB --> DB[(PostgreSQL + pgvector)]

    API --> R[LangGraph intent router]
    R --> QA[Question answering]
    R --> S[Summarization]
    R --> C[Comparison]
    R --> E[Extraction]
    DB --> H[Semantic search + BM25]
    H --> F[RRF + cross-encoder reranking]
    QA --> H
    F --> L[Gemini]
    S --> L
    C --> L
    E --> L
    L --> V[Citation validation]
    V --> A[Response with sources]
    V -->|Invalid QA: retry once| QA
```

## Tech Stack

| Layer | Technologies |
|---|---|
| Backend & frontend | Python, FastAPI, Streamlit |
| Agent orchestration | LangGraph |
| LLM | Google Gemini, google-genai |
| Embeddings & reranking | PyTorch, Sentence Transformers, MiniLM cross-encoder |
| Retrieval | pgvector, BM25, Reciprocal Rank Fusion (RRF) |
| Database | PostgreSQL |
| Evaluation | Recall@K, Precision@K, MRR, nDCG@K |

The hybrid retrieval pipeline uses 384-dimensional `all-MiniLM-L6-v2` embeddings, lexical search, rank fusion, and cross-encoder reranking. A separate developer evaluation workflow supports evidence-linked benchmark questions and human review.

## Quick Start

### Prerequisites

Python, Git, PostgreSQL 16 with pgvector, and a Gemini API key. The project was developed on Windows with PostgreSQL running in Ubuntu 24.04 on WSL2.

### 1. Install dependencies

Clone the repository and run these commands from its root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python -m pip install -r frontend/requirements.txt
```

### 2. Configure PostgreSQL

For a fresh Ubuntu 24.04 WSL installation, run inside Ubuntu:

```bash
sudo apt update
sudo apt install postgresql postgresql-16-pgvector
sudo service postgresql start
sudo -u postgres psql
```

For a new database, run in psql:

```sql
CREATE ROLE nexus_app LOGIN;
\password nexus_app
CREATE DATABASE nexus_ai OWNER nexus_app;
\c nexus_ai
CREATE EXTENSION IF NOT EXISTS vector;
\q
```

### 3. Configure environment

For a new installation, copy `.env.example` to `.env` and set your credentials:

```dotenv
APP_NAME=DOCUMENT-ANALYST
GEMINI_API_KEY=your_api_key
DB_HOST=127.0.0.1
DB_PORT=5432
DB_NAME=nexus_ai
DB_USER=nexus_app
DB_PASSWORD=your_database_password
```

Initialize the database tables from the repository root:

```powershell
python -c "from backend.app.ingestion.postgres_storage import initialize_document_schema; initialize_document_schema()"
python -c "from backend.app.conversations.storage import initialize_schema; initialize_schema()"
```

### 4. Run the application

Start PostgreSQL first (inside Ubuntu):

```bash
sudo service postgresql start
```

Run the backend and frontend in separate terminals with the virtual environment activated:

```powershell
uvicorn backend.app.main:app --reload
```

```powershell
streamlit run frontend/app.py
```

- Application: http://localhost:8501
- API documentation: http://127.0.0.1:8000/docs

Optional developer evaluation dashboard:

```powershell
streamlit run frontend/evaluation_dashboard.py --server.port 8502
```

## Project Status

The local MVP is complete. Citation validation checks reference integrity and document scope, not factual entailment. Large-document analysis uses representative chunks. Multi-document comparison history, production authentication, and deployment are future enhancements.
