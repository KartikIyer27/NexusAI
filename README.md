# NEXUS AI

### Agentic Document Intelligence & Knowledge Copilot

NEXUS AI is an agentic document intelligence application that combines
Retrieval-Augmented Generation (RAG), hybrid information retrieval,
LangGraph workflows, and PostgreSQL with pgvector.

It enables users to interact with documents through natural-language
questions, automatically suggested questions, document summaries,
multi-document comparisons, and structured information extraction,
while providing source references for generated answers.

## Key Features

### Document Intelligence

- Upload PDF, TXT, and Markdown documents.
- Automatic text extraction and overlapping text chunking.
- Local generation of 384-dimensional document embeddings.
- Automatically generated document-specific question suggestions.
- Persistent document-grounded conversations.
- Context-aware follow-up questions.
- Source citations and retrieved passage inspection.

### Advanced RAG

- Dense semantic retrieval using pgvector.
- Sparse keyword retrieval using BM25.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Document-scoped retrieval.
- Rule-based contextual query rewriting.
- Grounded answer generation using Gemini.

### Agentic AI

NEXUS AI uses LangGraph to organize document intelligence
operations into specialized workflows.

| Agent | Functionality |
|---|---|
| Question Answering | Document-grounded conversational RAG |
| Summarization | Document summaries and key takeaways |
| Comparison | Comparison of 2–5 selected documents |
| Information Extraction | Structured JSON extraction with citations |

The application also supports automatic intent classification,
conditional routing, citation validation, and bounded QA retries.

### Persistent Storage

- PostgreSQL for document metadata and conversation history.
- pgvector for document embeddings and vector similarity search.
- Persistent chat history across application restarts.
- Local filesystem storage for original documents.
- JSON storage for generated suggestions and evaluation datasets.

### Developer Evaluation Framework

A separate evaluation framework supports retrieval benchmarking
without requiring end users to participate in dataset verification.

Features include:

- Automatic evaluation question generation.
- Manual evaluation question creation.
- Evidence-to-chunk mapping.
- Human verification and review.
- Document-scoped retrieval evaluation.
- Comparison of semantic, hybrid, and reranked retrieval.
- Evaluation result persistence and visualization.

Supported metrics:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)

## System Architecture

```mermaid
flowchart TD

    U[User] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]

    API --> ING[Document Ingestion]
    API --> SG[Question Suggestions]
    API --> LG[LangGraph Workflow]

    ING --> EXT[Text Extraction]
    EXT --> CH[Text Chunking]
    CH --> EMB[Sentence Transformer Embeddings]
    EMB --> DB[(PostgreSQL + pgvector)]

    SG --> GEM[Gemini API]

    LG --> QA[Question Answering]
    LG --> SUM[Summarization]
    LG --> CMP[Document Comparison]
    LG --> EXTR[Information Extraction]

    QA --> RET[Hybrid Retrieval and Reranking]
    RET --> DB
    RET --> GEM

    SUM --> DB
    CMP --> DB
    EXTR --> DB

    SUM --> GEM
    CMP --> GEM
    EXTR --> GEM

    GEM --> VAL[Answer Validation]
    VAL --> API

    API --> HIST[(Conversation History)]
```

## Retrieval Pipeline

```mermaid
flowchart TD

    Q[User Question] --> RW[Contextual Query Rewriting]

    RW --> SEM[Semantic Search]
    RW --> BM[BM25 Keyword Search]

    SEM --> RRF[Reciprocal Rank Fusion]
    BM --> RRF

    RRF --> CE[Cross-encoder Reranking]

    CE --> TOP[Top-K Relevant Chunks]

    TOP --> LLM[Gemini LLM]

    LLM --> ANS[Grounded Answer with Citations]
```

### Retrieval Configuration

| Component | Implementation |
|---|---|
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimension | 384 |
| Chunk size | 1000 characters |
| Chunk overlap | 150 characters |
| Semantic similarity | Cosine similarity |
| Vector storage | PostgreSQL + pgvector |
| Sparse retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Default retrieval count | 5 chunks |

Semantic retrieval and keyword matching provide complementary
signals. RRF combines their rankings, and a cross-encoder
reranks the resulting candidate passages.

## Agentic Workflow

```mermaid
flowchart TD

    A[User Request] --> B[Intent Classification]

    B --> C{Conditional Router}

    C --> D[QA Agent]
    C --> E[Summary Agent]
    C --> F[Comparison Agent]
    C --> G[Extraction Agent]

    D --> H[Answer Validation]
    E --> H
    F --> H
    G --> H

    H --> I{Validation Passed?}

    I -->|Yes| J[Final Response]
    I -->|No| K{QA Retry Available?}

    K -->|Yes| L[Increase Retrieval Context]
    L --> D

    K -->|No| M[Validation Failure Response]

    J --> N[Response with Sources]
```

The workflow uses shared state, conditional edges, specialized
agent nodes, and a maximum of one validation-triggered QA retry.

Validation checks citation labels and document scope.
It does not independently prove factual entailment.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Agent orchestration | LangGraph |
| LLM | Google Gemini |
| LLM SDK | google-genai |
| Deep learning | PyTorch |
| Embeddings | Sentence Transformers |
| Reranking | Cross-encoder |
| Database | PostgreSQL |
| Vector database | pgvector |
| Database driver | Psycopg |
| Keyword retrieval | rank-bm25 |
| Data validation | Pydantic |
| Visualization | Plotly, Pandas |
| Version control | Git, GitHub |

## Project Structure

```text
NexusAI/
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   ├── api/
│   │   ├── conversations/
│   │   ├── core/
│   │   ├── evaluation/
│   │   ├── generation/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   ├── suggestions/
│   │   └── main.py
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│   ├── app.py
│   ├── api_client.py
│   ├── evaluation_dashboard.py
│   └── requirements.txt
│
├── scripts/
├── data/
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.14 (development environment)
- Git
- PostgreSQL 16
- pgvector extension
- Google Gemini API key
- Windows with Ubuntu 24.04 on WSL2 for the documented setup

The application uses CPU-based local embeddings and reranking.
A dedicated GPU is not required for the documented workflow.

### 1. Clone the repository

Clone this repository using its GitHub HTTPS URL.

```powershell
git clone <repository-url>
cd NexusAI
```

### 2. Create a Python virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r backend/requirements.txt
python -m pip install -r frontend/requirements.txt
python -m pip check
```

The embedding and reranking models may be downloaded from
Hugging Face during their first use.

### 4. Install PostgreSQL and pgvector

On Windows, install Ubuntu 24.04 through WSL if it is not
already available.

```powershell
wsl --install -d Ubuntu-24.04
```

Open Ubuntu:

```powershell
wsl -d Ubuntu-24.04
```

Inside Ubuntu:

```bash
sudo apt update
sudo apt install postgresql postgresql-16-pgvector
sudo service postgresql start
```

Open the PostgreSQL shell as the administrator:

```bash
sudo -u postgres psql
```

For a new database installation, create the application role,
set its password, and create the database.

```sql
CREATE ROLE nexus_app LOGIN;
```

Set the role password interactively:

```text
\password nexus_app
```

Create the database:

```sql
CREATE DATABASE nexus_ai OWNER nexus_app;
```

Connect to the database:

```text
\c nexus_ai
```

Enable pgvector:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Exit PostgreSQL:

```text
\q
```

### 5. Configure environment variables

From the repository root in PowerShell:

```powershell
Copy-Item .env.example .env
```

Configure the `.env` file:

```dotenv
APP_NAME=NEXUS AI
APP_VERSION=0.1.0
ENVIRONMENT=development

GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash

DB_HOST=127.0.0.1
DB_PORT=5432
DB_NAME=nexus_ai
DB_USER=nexus_app
DB_PASSWORD=your_database_password
```

The current interactive agents use gemini-3.6-flash,
while the shared provider's default model is configurable
through GEMINI_MODEL.

The selected models must be available to your Gemini API account.

Never commit the `.env` file containing credentials.

### 6. Initialize database tables

Run from the repository root with the virtual environment
activated and PostgreSQL running.

```powershell
python -c "from backend.app.ingestion.postgres_storage import initialize_document_schema; initialize_document_schema()"
```

```powershell
python -c "from backend.app.conversations.storage import initialize_schema; initialize_schema()"
```

The legacy JSON-to-PostgreSQL migration script is only needed
when migrating historical document data.
It is not required for a fresh installation.

## Running the Application

### Terminal 1 — PostgreSQL

```powershell
wsl -d Ubuntu-24.04
```

Inside Ubuntu:

```bash
sudo service postgresql start
```

### Terminal 2 — FastAPI

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### Terminal 3 — Streamlit

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

Application:

http://localhost:8501

### Optional — Developer Evaluation Dashboard

```powershell
streamlit run frontend/evaluation_dashboard.py --server.port 8502
```

Dashboard:

http://localhost:8502

## Application Modes

| Mode | Description |
|---|---|
| Auto | Automatically identifies QA, summary, or extraction intent for the selected document |
| Ask Questions | Document-grounded conversation |
| Summarize | Generates document summaries |
| Compare Documents | Compares multiple selected documents |
| Extract Information | Extracts structured data with JSON export |

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| POST | /documents/upload | Upload and process a document |
| GET | /documents/ | List uploaded documents |
| GET | /documents/{document_id}/chunks | Inspect document chunks |
| DELETE | /documents/{document_id} | Delete a document |
| GET | /documents/{document_id}/suggestions | Retrieve suggested questions |
| POST | /documents/{document_id}/suggestions | Generate suggestions |
| GET | /documents/{document_id}/conversation | Retrieve conversation history |
| DELETE | /documents/{document_id}/conversation | Clear conversation |
| POST | /generation/answer | Generate a RAG answer |
| POST | /generation/agent | Execute LangGraph agent workflow |

Retrieval and developer evaluation endpoints are also available
through the interactive Swagger documentation.

### Example Agent Request

```json
{
    "query": "Summarize this document",
    "document_ids": ["your-document-id"],
    "intent": "summarization",
    "top_k": 5,
    "persist_history": true
}
```

Supported explicit intents:

- qa
- summarization
- comparison
- extraction

Omit the intent field or set it to null to activate
automatic intent classification.

## Retrieval Evaluation

NEXUS AI includes a separate evaluation pipeline for measuring
and comparing retrieval strategies.

```mermaid
flowchart TD

    A[Document Chunks] --> B[Generate Evaluation Questions]

    B --> C[Evidence-to-Chunk Mapping]

    C --> D[Human Verification]

    D --> E[Verified Evaluation Dataset]

    E --> F[Semantic Retrieval]
    E --> G[Hybrid Retrieval]
    E --> H[Reranked Retrieval]

    F --> I[Metric Calculation]
    G --> I
    H --> I

    I --> J[Evaluation Results]

    J --> K[Evaluation Dashboard]
```

Evaluation data is kept separate from the user-facing
suggested-question workflow.

The evaluation framework supports reproducible retrieval
comparisons using verified relevant chunk identifiers.

Actual metric values depend on the documents, evaluation
dataset, retrieval configuration, and top-K selection.

## Current Limitations

- Gemini generation depends on API availability and quota.
- Scanned PDFs requiring OCR are not currently supported.
- Intent classification and query rewriting are rule-based.
- Multilingual retrieval and typo correction are limited.
- Large-document summaries, comparisons, and extractions
  use representative chunks rather than exhaustive analysis.
- Multi-document comparison history is session-based.
- Structured extraction JSON export is session-based.
- Citation validation checks references and document scope
  rather than semantic factual correctness.
- The application is designed for local development and
  does not currently provide production authentication
  or multi-user isolation.

## Future Enhancements

- Multi-provider LLM fallback and improved reliability.
- Streaming response generation.
- Multilingual and typo-tolerant retrieval.
- Hierarchical full-document summarization.
- Persistent multi-document conversations.
- OCR and additional document formats.
- Vector indexing and retrieval optimization for large datasets.
- Authentication and user-specific workspaces.
- Docker-based packaging and cloud deployment.
- Semantic answer-faithfulness evaluation.

## Project Status

Functional local MVP completed.

Implemented features include document ingestion,
hybrid retrieval, cross-encoder reranking, LangGraph
agent workflows, persistent document conversations,
structured extraction, and a developer evaluation framework.

Production deployment and advanced scalability
enhancements are planned future work.