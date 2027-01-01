# Researchly

[![CI](https://github.com/Md-Arif-hasnat99/Researchly/actions/workflows/ci.yml/badge.svg)](https://github.com/Md-Arif-hasnat99/Researchly/actions/workflows/ci.yml) [![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE) ![Node.js](https://img.shields.io/badge/Node.js-20%2B-339933) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)

**An AI research assistant that turns scientific PDFs into a searchable, citation-backed research library.** Upload papers, ask questions across selected documents, and inspect the paper and page references behind the answers. Researchly combines document ingestion, semantic retrieval and Gemini generation in a full-stack application.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [RAG and document processing](#rag-and-document-processing)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Database](#database)
- [Testing and evaluation](#testing-and-evaluation)
- [Security and reliability](#security-and-reliability)
- [Performance and observability](#performance-and-observability)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)

## Features

| Capability | Implementation |
| --- | --- |
| Authentication | Supabase email/password registration, login and session management |
| Paper library | Upload, list, inspect and delete PDF files; dashboard and processing status |
| Document ingestion | Page-by-page extraction, overlapping chunks, metadata and embeddings |
| Semantic retrieval | pgvector cosine similarity, with optional paper filtering |
| Hybrid retrieval | Vector and full-text search with Reciprocal Rank Fusion in the retrieval module |
| AI chat | Grounded Gemini answers, streaming responses and Markdown rendering |
| Citations | Numbered source excerpts with paper title, page and section |
| Conversations | Persistent messages, citations and conversation management |
| RAG evaluation | CLI for retrieval metrics, generation quality and baseline comparisons |
| Research tools | Dedicated comparison, literature review and research gap workflows are planned |

Hybrid retrieval and optional reranking are available for evaluation. The normal chat path uses vector retrieval and one configured generation model. Chat reranking is disabled by the rate-limit fix in [PR #33](https://github.com/Md-Arif-hasnat99/Researchly/pull/33).

## Architecture

```mermaid
flowchart LR
    U[Researcher] --> WEB[React and Vite SPA]
    WEB <-->|Sign in and session| AUTH[Supabase Auth]
    WEB <-->|HTTPS / JWT / SSE| API[FastAPI]
    subgraph Backend
        API --> ING[PDF ingestion]
        API --> RAG[RAG pipeline]
        API --> OBS[Logging and rate limiting]
    end
    subgraph Supabase
        AUTH
        STORAGE[(PDF Storage)]
        DB[(PostgreSQL and pgvector)]
    end
    subgraph Google Gemini
        EMB[Embedding model]
        GEN[Generation model]
    end
    API --> STORAGE
    API --> DB
    ING --> STORAGE
    ING --> EMB
    ING --> DB
    RAG --> EMB
    RAG --> DB
    RAG --> GEN
```

The browser authenticates using Supabase and passes its access token to FastAPI. The backend verifies identity, scopes data access to the authenticated user, and manages storage, retrieval and AI calls. Model credentials and the Supabase service role key stay on the server.

## RAG and document processing

### PDF ingestion

```mermaid
flowchart TD
    A[Upload PDF] --> B{Valid PDF and size?}
    B -->|No| C[Return validation error]
    B -->|Yes| D[Save PDF and paper record]
    D --> E[Schedule background ingestion]
    E --> F[Extract page text with PyMuPDF]
    F --> G[Split into overlapping text chunks]
    G --> H[Generate 768-dimensional embeddings in batches]
    H --> I[Persist chunks and metadata in PostgreSQL]
    I --> J[Mark paper ready]
    F -. processing error .-> K[Mark paper failed]
    H -. embedding error .-> K
    I -. storage error .-> K
```

Paper statuses are `uploaded`, `processing`, `ready` and `failed`. Chunks preserve source page, section and ordering. The current chunker defaults to 500 characters with 100 characters of overlap. Text extraction requires machine-readable PDF text; scanned image-only documents need OCR support in a future workflow.

### Citation-backed chat

```mermaid
sequenceDiagram
    actor User
    participant Web as React client
    participant API as FastAPI
    participant Emb as Gemini embeddings
    participant DB as Supabase pgvector
    participant Gen as Gemini generation
    User->>Web: Ask a question and select papers
    Web->>API: POST /api/chat/stream with JWT
    API->>DB: Validate scope and save user message
    API->>Emb: Embed question
    Emb-->>API: Query vector
    API->>DB: Retrieve relevant owned paper chunks
    DB-->>API: Ranked excerpts
    API-->>Web: SSE citations
    alt Relevant context available
        API->>Gen: Generate answer using excerpts
        loop Answer tokens
            Gen-->>API: Text increment
            API-->>Web: SSE token
        end
    else No relevant context
        API-->>Web: SSE fallback answer
    end
    API->>DB: Persist answer and citations
    API-->>Web: SSE done
    Web-->>User: Answer with source references
```

The generation prompt instructs Gemini to use supplied excerpts, reference numbered sources, and state when evidence is missing. Conversation history is stored, while each generation currently receives the latest question and retrieved context. Citations identify the excerpts supplied to the model and can be inspected in the UI.

### Hybrid search and evaluation

```mermaid
flowchart LR
    Q[Query] --> V[Vector retrieval]
    Q --> K[PostgreSQL full-text retrieval]
    V --> R[Reciprocal Rank Fusion]
    K --> R
    R --> T[Top-K candidate chunks]
    T --> E[Evaluate retrieval quality]
    T -. optional evaluation reranking .-> RR[Gemini reranker]
    RR --> E
```

Vector retrieval captures conceptual similarity. Keyword retrieval helps with exact scientific names, abbreviations and dataset identifiers. Rank fusion combines the two lists without requiring comparable raw scores. Chat currently uses the vector path; the evaluation CLI can compare hybrid, vector and keyword retrieval independently.

## Technology stack

| Layer | Technology |
| --- | --- |
| Frontend | React 18, Vite 6, TypeScript 5, React Router |
| UI | Tailwind CSS, Framer Motion, Lucide, React Markdown |
| Backend | Python 3.10+, FastAPI, Uvicorn, Pydantic |
| AI | Google Gen AI SDK, Gemini embeddings and generation |
| PDF extraction | PyMuPDF |
| Database | Supabase PostgreSQL, pgvector, full-text search |
| Authentication and storage | Supabase Auth, private PDF bucket |
| Tooling | npm workspaces, Ruff, ESLint, pytest, Vitest, React Testing Library |
| CI | GitHub Actions |

## Project structure

```text
Researchly/
├── apps/
│   ├── web/                      # React application
│   │   ├── src/
│   │   │   ├── components/       # Layout, paper, chat and UI components
│   │   │   ├── context/          # Authentication state
│   │   │   ├── lib/              # API and Supabase clients
│   │   │   ├── pages/            # Dashboard, papers, chat, settings, auth
│   │   │   ├── tests/            # Frontend tests
│   │   │   └── types/            # API and database types
│   │   └── package.json
│   └── api/                      # FastAPI application
│       ├── app/
│       │   ├── api/              # Health, auth, papers and chat routes
│       │   ├── core/             # Config, security, storage, logging and retries
│       │   ├── schemas/          # Pydantic contracts
│       │   ├── rag/
│       │   │   ├── ingestion/    # PDF extraction, chunking and persistence
│       │   │   ├── embeddings/   # Gemini document and query embeddings
│       │   │   ├── retrieval/    # Vector, keyword, hybrid and reranking
│       │   │   ├── generation/   # Grounded and streaming answers
│       │   │   └── pipeline.py    # Chat orchestration
│       │   ├── evaluation/      # Dataset runner, metrics, judge and reports
│       │   └── main.py           # Application factory and routing
│       ├── tests/
│       └── requirements.txt
├── packages/shared/              # Shared TypeScript domain types
├── supabase/migrations/           # Versioned schema, policies and search SQL
├── .github/workflows/ci.yml
├── .env.example
├── package.json
└── README.md
```

## Quick start

### Prerequisites

- Node.js 20 or later and npm.
- Python 3.10 or later.
- A Supabase project and Gemini API key with access to the configured models.
- Supabase CLI if using local Supabase or CLI migrations. A Docker runtime is required for local Supabase.

### Install dependencies

```bash
git clone https://github.com/Md-Arif-hasnat99/Researchly.git
cd Researchly
npm ci
npm run build -w @researchly/shared
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Then install Python dependencies from the repository root:

```bash
python -m pip install -r apps/api/requirements.txt
```

### Configure Supabase

Create a Supabase project and apply the SQL migrations in `supabase/migrations/` in filename order, using the SQL editor or the Supabase CLI. These migrations create the tables, vector and keyword search functions, indexes, row-level security, and storage policies for the private `papers` bucket. Configure email authentication and allowed redirect URLs.

For a local Supabase stack, run `supabase start` from the repository root. A fresh local database can be initialized with `supabase db reset`; this command recreates local database data. Use `supabase db push` for pending migrations after deliberately linking the intended hosted project.

### Configure environment files

Copy `.env.example` to `apps/api/.env` and fill in the backend credentials. Create `apps/web/.env.local` separately with only the public frontend settings:

```dotenv
VITE_SUPABASE_URL=https://your-project.supabase.co
VITE_SUPABASE_ANON_KEY=your_supabase_anon_key
VITE_API_URL=http://localhost:8000/api
```

### Run locally

Start the backend in one terminal with the virtual environment active:

```bash
cd apps/api
python -m uvicorn app.main:app --reload --port 8000
```

In another terminal at the repository root:

```bash
npm run dev
```

| Service | Local URL |
| --- | --- |
| Web application | http://localhost:3000 |
| API | http://localhost:8000/api |
| OpenAPI documentation | http://localhost:8000/docs |
| Health | http://localhost:8000/api/health |
| Readiness | http://localhost:8000/api/health/ready |

Register or sign in, upload a research PDF, wait for its status to become `ready`, then open chat and ask a question about the paper.

## Configuration

| Variable | Purpose / default |
| --- | --- |
| `VITE_SUPABASE_URL` | Supabase project URL |
| `VITE_SUPABASE_ANON_KEY` | Public Supabase client key |
| `VITE_API_URL` | `http://localhost:8000/api` |
| `SUPABASE_URL` | Backend Supabase project URL |
| `SUPABASE_ANON_KEY` | Backend public Supabase key |
| `SUPABASE_SERVICE_ROLE_KEY` | Backend-only privileged key |
| `GEMINI_API_KEY` | Backend-only Gemini API key |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001`, configured for 768 dimensions |
| `GEMINI_GENERATION_MODEL` | `models/gemini-3.8-flash` (repository default) |
| `ENVIRONMENT` | `development` |
| `CORS_ORIGINS` | Local development origins; restrict in production |
| `MAX_UPLOAD_MB` | `50` |
| `DEFAULT_TOP_K` | `5` |
| `DEFAULT_SIMILARITY_THRESHOLD` | `0.65` |
| `RATE_LIMIT_ENABLED` | `true` |
| `RATE_LIMIT_REQUESTS` | `120` per 60 seconds |
| `RATE_LIMIT_AI_REQUESTS` | `30` per 60 seconds |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` |
| `RATE_LIMIT_AI_WINDOW_SECONDS` | `60` |
| `TRUST_PROXY_HEADERS` | `false`; enable behind a trusted proxy as required in production |

Gemini names shown here are the configured repository defaults. Check `/api/health/ready` with your own credentials to verify model availability. Changing an embedding model can require re-embedding existing papers to keep document and query vectors compatible.

## API reference

All application routes use the `/api` prefix. Protected routes require `Authorization: Bearer <supabase-access-token>`. Interactive request and response schemas are available in `/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Liveness check |
| GET | `/health/ready` | Dependency and model readiness |
| GET | `/auth/me` | Current user profile |
| GET | `/auth/session` | Validate current session |
| POST | `/papers` | Upload PDF using multipart field `file` |
| GET | `/papers` | List owned papers |
| GET | `/papers/{paper_id}` | Get paper details |
| DELETE | `/papers/{paper_id}` | Delete paper |
| GET | `/papers/{paper_id}/chunks` | Inspect extracted chunks |
| POST | `/papers/{paper_id}/ingest` | Trigger paper ingestion |
| POST | `/chat` | Generate a buffered answer |
| POST | `/chat/stream` | Stream answer with Server-Sent Events |
| GET | `/conversations` | List conversations |
| GET | `/conversations/{id}` | Conversation messages and citations |
| DELETE | `/conversations/{id}` | Delete conversation |

Authentication registration and login are handled by Supabase Auth from the frontend. The retrieval module is used internally; standalone search and research-tool endpoints are planned.

Example chat request body:

```json
{
  "query": "What are the main findings and limitations?",
  "top_k": 5,
  "similarity_threshold": 0.65
}
```

Supply `paper_ids` as an array of owned paper UUIDs to scope retrieval, or `conversation_id` to continue an existing conversation. The streaming endpoint emits `citations`, `token`, `done` and, on failure, `error` events.

API errors use a consistent response body:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed: query: invalid value"
  }
}
```

Responses also expose request IDs and, when available, retry hints for rate-limit errors.

## Database

```mermaid
erDiagram
    AUTH_USERS ||--|| PROFILES : has
    AUTH_USERS ||--o{ PAPERS : owns
    AUTH_USERS ||--o{ CONVERSATIONS : owns
    PAPERS ||--o{ PAPER_CHUNKS : contains
    CONVERSATIONS ||--o{ MESSAGES : contains
    MESSAGES ||--o{ CITATIONS : references
    PAPERS ||--o{ CITATIONS : identifies
    PAPER_CHUNKS ||--o{ CITATIONS : sources
    AUTH_USERS {
        uuid id PK
    }
    PROFILES {
        uuid id PK, FK
    }
    PAPERS {
        uuid id PK
        uuid user_id FK
        text title
        text status
        text file_path
    }
    PAPER_CHUNKS {
        uuid id PK
        uuid paper_id FK
        text content
        int page_number
        int chunk_index
        vector embedding
    }
    CONVERSATIONS {
        uuid id PK
        uuid user_id FK
        text title
    }
    MESSAGES {
        uuid id PK
        uuid conversation_id FK
        text role
        text content
    }
    CITATIONS {
        uuid id PK
        uuid message_id FK
        uuid paper_id FK
        uuid chunk_id FK
        int page_number
    }
```

The schema is managed by SQL migrations. The `paper_chunks.embedding` column has a fixed vector width of 768. A vector index supports cosine search, PostgreSQL full-text indexes support keyword search, and relational indexes support ownership filters and frequently accessed lists. PDF objects use user-scoped paths and storage policies. Row-level security protects user data, while privileged backend queries also enforce ownership explicitly.

## Testing and evaluation

### Development commands

| Command (repository root) | Purpose |
| --- | --- |
| `npm run dev` | Start frontend |
| `npm run build` | Build shared package and frontend |
| `npm test` | Run Vitest suite |
| `npm run typecheck` | Type-check frontend |
| `npm run lint` | Run frontend ESLint |
| `npm run test -w web` | Frontend tests in watch mode |

Backend commands, from `apps/api` with the virtual environment active:

```bash
python -m pytest tests
python -m pytest tests/test_chat.py -v
ruff check .
ruff format --check .
```

The backend suite covers authentication, paper ownership, ingestion, embedding dimensions, retrieval, generation, streaming, reliability and evaluation. The frontend suite covers routing, papers, dashboard, chat scoping, streaming and error handling. GitHub Actions runs automated verification for main and pull requests.

### RAG quality evaluation

Run the evaluation CLI against a dataset containing labeled queries and relevant paper/page references:

```bash
cd apps/api
python -m app.evaluation --user-id YOUR_LIBRARY_OWNER_UUID --mode vector --no-generate
python -m app.evaluation --user-id YOUR_LIBRARY_OWNER_UUID --mode hybrid --k 5
python -m app.evaluation --help
```

Replace the UUID placeholder with the actual library owner. Use `--dataset`, `--rerank`, `--no-rerank`, `--out`, `--markdown` and `--baseline` to configure experiments and compare reports. Vector and hybrid retrieval require Gemini query embeddings even when generation is skipped.

The harness scores retrieval hit rate, recall, precision and reciprocal rank, and optionally uses AI judging for faithfulness, answer relevance, context relevance and citation accuracy. Reports record model and configuration information for comparison. See the [example dataset](apps/api/app/evaluation/datasets/example.json).

## Security and reliability

- JWT authentication, ownership checks and Supabase row-level security.
- Private PDF storage, file size limits and content validation.
- Input validation and consistent error messages.
- Restricted production CORS, request rate limits and AI-specific request budgets.
- Retry handling for transient external service failures and quota-aware errors.
- Request correlation IDs, structured logging and health/readiness probes.
- Cached clients where supported, and server-only handling of privileged credentials.

Never commit `.env` or `.env.local`. Store deployment credentials in the hosting platform's secret management system. Ensure the configured storage limit matches the API upload limit, configure trusted proxy headers correctly, and apply current migrations before deployment.

### Gemini rate limits

A normal chat request uses an embedding call and, when relevant context exists, an answer-generation call. Disabling LLM reranking removes its additional Gemini request. Document ingestion has its own batched embedding workload. The rate-limit fix logs the failing operation (`document_embedding`, `query_embedding`, `answer_generation` or `answer_stream`), model, provider status and retry delay. Quota errors in embeddings stop automatic retries; the UI displays retry guidance where provided. Provider quotas still apply per configured project and model.

## Performance and observability

Implemented measures include asynchronous background PDF ingestion, bounded concurrent document embedding batches, streaming chat, route-level frontend code splitting, and database indexes. Background ingestion currently runs inside the API process; a durable job queue is a future improvement.

Use the readiness endpoint, application logs and request IDs to diagnose problems. Track API latency, time to first answer token, ingestion duration, rate-limit frequency, retrieval quality and error rate. Suggested initial service targets are API p95 below 2 seconds and RAG query p95 below 3 seconds; these are goals to measure under realistic workloads, and not verified benchmarks.

## Deployment

| Component | Deployment approach |
| --- | --- |
| Frontend | Static hosting such as Vercel or Netlify; repository root build `npm ci && npm run build`, output `apps/web/dist` |
| Backend | Python hosting such as Render, Railway or Fly.io; working directory `apps/api` |
| Database, auth and storage | Supabase hosted or separately managed deployment |

Backend build and start commands from `apps/api`:

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Use the listening port required by your host. Set the frontend's `VITE_API_URL` to the deployed backend including `/api`. Configure SPA routing to serve `index.html` for client-side routes, and set production backend CORS to the deployed frontend's HTTPS origin.

Before production deployment:

- Apply migrations and verify private storage and authentication policies.
- Set secrets, production environment and trusted proxy settings.
- Verify both health endpoints and PDF upload, retrieval and streaming through the deployed proxy.
- Monitor quota usage, API latency, failures and database connection utilization.
- Configure database backups and test restoration procedures.

## Troubleshooting

| Symptom | Checks |
| --- | --- |
| Backend fails to start | Validate required environment variables, production CORS and proxy settings |
| Authentication fails | Check Supabase URL, public key, token expiry and auth redirect settings |
| Upload rejected | Check PDF format, 50 MB limit, storage bucket and permissions |
| Paper fails during processing | Inspect the paper error and backend request logs; check extraction and embedding credentials |
| Paper has no searchable chunks | Verify the PDF contains selectable text and is ready |
| Gemini quota error | Find `Gemini capacity limit` in logs, inspect operation/model and follow the retry delay |
| Model unavailable | Verify configured Gemini names and project access using readiness |
| Embedding dimension mismatch | Verify the model and explicit 768-dimensional output; re-embed if needed |
| Chat cannot find evidence | Select relevant ready papers, rephrase the question or inspect retrieval quality |
| Stream buffered by proxy | Ensure SSE responses are passed through without response buffering |
| Frontend cannot access API | Verify `VITE_API_URL` includes `/api` and backend CORS permits the frontend |

## Roadmap

Current development priorities include reducing AI quota pressure, improving retrieval quality and evaluating citation grounding. Planned work includes dedicated paper comparison, literature review and research gap tools; OCR and figure/table extraction; conversation-aware follow-up questions; durable ingestion jobs; export, shared libraries and reference-manager imports; and richer evaluation and monitoring dashboards.

## Contributing

Create a focused branch from current `main`, implement the change, run the appropriate frontend and backend checks, and open a pull request with a clear description of behavior and verification. Follow the existing TypeScript and Python coding conventions, keep migrations versioned and use descriptive conventional commit messages such as `fix(chat): reduce Gemini requests`.

## License and support

Researchly is licensed under the [Apache License 2.0](LICENSE). Report bugs and feature requests through [GitHub Issues](https://github.com/Md-Arif-hasnat99/Researchly/issues).

Built with React, Vite, FastAPI, Supabase, pgvector, Google Gemini and PyMuPDF.
