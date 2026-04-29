# Power Tool Support — GraphRAG Application

An AI-powered customer support system for power tool documentation. Customers describe faults, error codes, and symptoms; the system retrieves relevant knowledge from a graph-augmented vector store and generates structured troubleshooting guidance.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Graph Schema](#graph-schema)
- [Query Pipeline](#query-pipeline)
- [Guardrails](#guardrails)
- [Prerequisites](#prerequisites)
- [First-Time Setup](#first-time-setup)
- [Running the Application](#running-the-application)
- [Ingesting Documents](#ingesting-documents)
- [Service URLs](#service-urls)
- [Configuration Reference](#configuration-reference)
- [Evaluation](#evaluation)
- [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        Gradio UI  :7860                     │
│          Admin Tab (upload/index) │ Support Chat Tab        │
└───────────────────┬───────────────┴────────────┬────────────┘
                    │ HTTP                        │ HTTP
┌───────────────────▼─────────────────────────────▼──────────┐
│                   FastAPI Backend  :8000                    │
│                                                             │
│  POST /admin/upload  →  POST /admin/index/{file}            │
│  POST /query/chat    →  GET  /query/product-lines  etc.     │
│                                                             │
│  ┌──────────────┐   ┌──────────────┐   ┌────────────────┐  │
│  │  Guardrails  │   │  Retriever   │   │  LLM Client    │  │
│  │  (input +    │   │  Graph trav. │   │  Nvidia NIM    │  │
│  │   output)    │   │  + Vector    │   │  Gemma 4 31B   │  │
│  └──────────────┘   │  + Reranker  │   └────────────────┘  │
│                     └──────┬───────┘                        │
└────────────────────────────┼───────────────────────────────┘
                             │ Bolt / HTTP
┌────────────────────────────▼───────────────────────────────┐
│                    Neo4j  :7687 / :7474                     │
│          Knowledge Graph  +  Vector Index (BGE-M3)          │
└────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                  Langfuse  :3000  (monitoring)               │
└─────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Google Gemma 4 31B — Nvidia DGX Cloud (NIM API) |
| Embedding model | BAAI/bge-m3 (sentence-transformers, GPU) |
| Reranker | BAAI/bge-reranker-v2-m3 (CrossEncoder, GPU) |
| Graph database | Neo4j 5.18 Community (Docker) |
| Vector index | Neo4j built-in vector index (cosine, 1024-dim) |
| Backend API | FastAPI (Python 3.12) |
| Frontend | Gradio |
| Document loaders | LangChain (PDF, DOCX, TXT) |
| Guardrails | Microsoft Presidio + better-profanity + regex |
| Monitoring | Langfuse (Docker) |
| Evaluation | RAGAS + DeepEval |

---

## Graph Schema

Documents are parsed into a structured knowledge graph. The node and relationship model is:

```
(ProductLine)
      ▲
      │ BELONGS_TO
(Product)
      ▲
      │ BELONGS_TO
(Model) ──TRIGGERS──► (ErrorCode) ──RESOLVED_BY──► (ResolutionStep)
  │                        │                               │
  │ EXHIBITS               │ MENTIONED_IN        NEXT_STEP │
  ▼                        ▼                               ▼
(Symptom) ──CAUSED_BY──► (ErrorCode)          (ResolutionStep)
  │
  │ RESOLVED_BY
  ▼
(ResolutionStep)

(Model) ──DOCUMENTED_IN──► (DocumentChunk) ──SOURCED_FROM──► (Document)
(ErrorCode) ──MENTIONED_IN──► (DocumentChunk)
```

---

## Query Pipeline

Every support chat query goes through this pipeline:

```
User query (issue description + symptoms + error codes)
        │
        ▼
1. INPUT GUARDRAILS
   ├── PCI data detected      → BLOCK (ask user to remove card info)
   ├── Profanity detected     → BLOCK (ask user to rephrase)
   ├── PII detected           → BLOCK (ask user to remove personal info)
   └── PHI detected           → REDACT and continue
        │
        ▼
2. GRAPH TRAVERSAL
   Exact-match walk from Model / ErrorCode / Symptom nodes
   → ResolutionSteps + linked DocumentChunks
        │
        ▼
3. VECTOR SEARCH
   BGE-M3 embeds the query → cosine search over DocumentChunk embeddings
   Retrieves top 20 candidate chunks
        │
        ▼
4. RERANKING
   BGE-reranker-v2-m3 cross-encoder scores each (query, chunk) pair
   Keeps top 5 by relevance score
        │
        ▼
5. CONTEXT ASSEMBLY
   Graph results + reranked vector results merged into a single prompt context
   Truncated to fit the LLM context window (8192 tokens)
        │
        ▼
6. LLM GENERATION
   Gemma 4 31B on Nvidia DGX Cloud generates structured response
   (Diagnosis → Resolution Steps → Escalation)
        │
        ▼
7. OUTPUT GUARDRAILS
   Presidio scans LLM response → redacts any PII/PHI that leaked from docs
        │
        ▼
Response with answer + citations returned to Gradio UI
```

---

## Document Ingestion Pipeline

When a document is uploaded and indexed via the Admin tab:

```
Upload (PDF / DOCX / TXT)
        │
        ▼
Load pages  →  Split into 800-char chunks (100-char overlap)
        │
        ▼
Per chunk: Gemma 4 31B extracts structured entities (JSON)
   - ProductLines, Products, Models
   - ErrorCodes with severity + model links
   - Symptoms + related error codes
   - ResolutionSteps (numbered actions)
        │
        ▼
Upsert to Neo4j knowledge graph (MERGE — idempotent, safe to re-index)
        │
        ▼
BGE-M3 (GPU) embeds all chunks in batch
        │
        ▼
Store embeddings in Neo4j vector index + link chunks to entities
```

---

## Guardrails

Input and output are scanned on every query. Each check can be toggled independently via `.env`.

| Trigger | Scope | Action | Library |
|---|---|---|---|
| PCI (card numbers) | Input | Block | Regex (Visa / MC / Amex / Discover) |
| Profanity | Input | Block | better-profanity |
| PII (name, phone, email, SSN, passport, driver licence) | Input | Block | Microsoft Presidio |
| PHI (medical licence, NPI) | Input | Redact, continue | Microsoft Presidio |
| PII / PHI leak in LLM response | Output | Redact | Microsoft Presidio |

---

## Prerequisites

- **OS:** Windows 10/11 (or Linux)
- **Python:** 3.12
- **GPU:** NVIDIA GPU with 12 GB+ VRAM (tested on RTX 3060)
- **CUDA driver:** 12.x or 13.x
- **Docker Desktop:** running
- **Nvidia DGX Cloud API key:** from [build.nvidia.com](https://build.nvidia.com)

---

## First-Time Setup

### 1. Clone / navigate to the project

```bash
cd "C:\Data\Frontline Projects\GraphRAG-Gradio-RAGAS-DeepEval"
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install PyTorch with CUDA support

Check your driver version first:
```bash
nvidia-smi
```

Install PyTorch matching your driver (CUDA 12.x / 13.x driver → use cu124):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Verify GPU is visible:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 5. Install Presidio NLP model

```bash
pip install presidio-analyzer presidio-anonymizer better-profanity
python -m spacy download en_core_web_lg
```

### 6. Configure environment variables

Copy `.env` and fill in your Nvidia API key:

```
LLM_API_KEY=nvapi-<your-key-here>
```

All other defaults in `.env` are pre-configured for local development.

---

## Running the Application

Start services in this order. Each step requires its own terminal.

### Step 1 — Infrastructure (Neo4j + Langfuse)

```bash
docker compose up -d
```

Wait ~60 seconds for Neo4j to become healthy:
```bash
docker compose ps
```
All services should show `healthy` or `running` before proceeding.

### Step 2 — FastAPI Backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Confirm it is running:
```
http://localhost:8000/health
```
Expected response: `{"status": "ok", ...}`

### Step 3 — Gradio Frontend

```bash
python frontend/app.py
```

Open the UI:
```
http://localhost:7860
```

### Stopping everything

```bash
# Stop Docker services
docker compose down

# Stop backend and frontend with Ctrl+C in their terminals
```

---

## Ingesting Documents

1. Open `http://localhost:7860`
2. Go to the **Admin — Knowledge Base** tab
3. Click **Select documents** and choose one or more PDF / DOCX / TXT files
4. Click **Upload & Index**
5. Watch the ingestion log — each chunk is extracted and embedded in sequence
6. When complete, click **Refresh Stats** to see node counts in the knowledge graph

To re-index from scratch (clean slate):

1. Open Neo4j Browser at `http://localhost:7474`
2. Login: `neo4j` / `graphrag_password`
3. Run: `MATCH (n) DETACH DELETE n`
4. Restart the FastAPI backend (schema is re-initialized on startup)
5. Re-upload and index your documents

---

## Service URLs

| Service | URL | Credentials |
|---|---|---|
| Gradio UI | http://localhost:7860 | — |
| FastAPI backend | http://localhost:8000 | — |
| FastAPI interactive docs | http://localhost:8000/docs | — |
| Neo4j Browser | http://localhost:7474 | neo4j / graphrag_password |
| Langfuse monitoring | http://localhost:3000 | (set on first login) |

---

## Configuration Reference

All settings are in `.env`. The backend reads them via `backend/config.py`.

```env
# ── LLM (Nvidia DGX Cloud) ───────────────────────────────────────────────────
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_MODEL_NAME=google/gemma-4-31b-it
LLM_API_KEY=nvapi-<your-key>
LLM_TEMPERATURE=0.1
LLM_MAX_TOKENS=2048
LLM_CONTEXT_WINDOW=8192
LLM_TIMEOUT=120

# ── Neo4j ─────────────────────────────────────────────────────────────────────
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=graphrag_password

# ── Embeddings (GPU) ──────────────────────────────────────────────────────────
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cuda           # set to "cpu" if no GPU
EMBEDDING_BATCH_SIZE=128

# ── Reranker (GPU) ────────────────────────────────────────────────────────────
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_DEVICE=cuda            # set to "cpu" if no GPU
RERANKER_TOP_N=5

# ── Retrieval ─────────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K=20              # vector search candidates before reranking
GRAPH_HOP_DEPTH=2

# ── Guardrails ────────────────────────────────────────────────────────────────
GUARDRAILS_ENABLED=true
GUARDRAILS_BLOCK_PCI=true
GUARDRAILS_BLOCK_PROFANITY=true
GUARDRAILS_BLOCK_PII=true
GUARDRAILS_REDACT_PHI=true

# ── Langfuse ──────────────────────────────────────────────────────────────────
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000
```

**Running without a GPU:** Set `EMBEDDING_DEVICE=cpu` and `RERANKER_DEVICE=cpu`. Ingestion and query latency will be significantly higher.

---

## Evaluation

Test cases and evaluation scripts are in the `evaluation/` directory.

**Generate synthetic test set from indexed documents:**
```bash
python evaluation/generate_testset.py
```

**Run RAGAS evaluation:**
```bash
python evaluation/ragas_eval.py
```

**Run DeepEval evaluation:**
```bash
python evaluation/deepeval_eval.py
```

Results are written to `evaluation/ragas_results.json` and printed to console.

---

## Troubleshooting

**`AssertionError: Torch not compiled with CUDA enabled`**
Reinstall PyTorch with the CUDA wheel:
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**`requests.exceptions.ReadTimeout` when calling Nvidia API**
The model may be cold-starting. Increase `LLM_TIMEOUT` in `.env` to `180` and retry. If it persists, verify the model name with:
```bash
curl https://integrate.api.nvidia.com/v1/models -H "Authorization: Bearer $LLM_API_KEY"
```

**Models not linked to Products in Neo4j**
The LLM-extracted `product_name` for a model didn't match any stored `Product.name`. Run this repair query in Neo4j Browser to fix existing orphaned nodes:
```cypher
MATCH (m:Model)
WHERE m.product_name IS NOT NULL AND m.product_name <> ""
AND NOT (m)-[:BELONGS_TO]->(:Product)
MATCH (p:Product)
WHERE toLower(trim(p.name)) = toLower(trim(m.product_name))
MERGE (m)-[:BELONGS_TO]->(p)
RETURN m.model_number AS Model, p.name AS LinkedTo
```

**Neo4j not starting (Docker)**
```bash
docker compose logs neo4j
```
If heap errors appear, increase Docker Desktop memory allocation to at least 6 GB.

**`urllib3` version warning on startup**
```bash
pip install --upgrade urllib3 requests
```
