![DR_AIJSONA Logo](assets/dr_aijsona.png)

![Version](https://img.shields.io/badge/version-v2.3.0-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)
![Ollama](https://img.shields.io/badge/Ollama-Local-white?style=flat&logo=ollama)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker)
![Nginx](https://img.shields.io/badge/Nginx-Proxy-009639?style=flat&logo=nginx)

# DR_AIJSONA - Enterprise JSON Analytics Engine

A high-performance, security-first RAG (Retrieval-Augmented Generation) engine designed to analyze complex JSON datasets while enforcing strict data access policies. Optimized for ERP integrations and VPS deployment.

---

## 🔐 Advanced Security Features

- **PBAC (Policy-Based Access Control)**  
  Restricts AI knowledge based on user roles (Admin, Manager, Staff, etc.)

- **JWT Authentication**  
  Integrates with external ERP tokens for role-based identity

- **Role-Isolated Vector DBs**  
  Separate FAISS indexes per role to prevent data leakage

- **Dynamic Chain Construction**  
  AI pipeline adapts dynamically based on user permissions

---

## 🛠️ Microservices Architecture

```
User Query + JWT
        ↓
   [Nginx Proxy]
        ↓
[FastAPI Engine (PBAC Layer)]
        ↓
 Check Role Index
        ↓
 [Role-Specific FAISS]
        ↓
 [Re-Ranker (Flashrank)]
        ↓
 [Ollama Local LLM]
```

---

## 📂 Project Structure

```
DR_AIJSONA/
├── data/                  # Raw JSON files
├── schemas/               # JSON schema definitions
├── policy.json            # PBAC rules
├── faiss_index/           # Role-based vector DBs (one folder per index generation)
│   ├── current_version.json
│   └── <generation>/<role>/
├── cache_data/            # Exact match query cache
├── semantic_cache_data/   # Semantic cache (<generation>/<role>/)
├── src/
│   ├── api.py             # Endpoints, caches, RAG chain
│   ├── brain.py           # Index generations, per-role retrievers
│   └── loader.py          # Policy-aware loader with relation resolver
├── tests/                 # Behavioural tests (see "Running the Tests")
├── .env
├── Dockerfile
└── docker-compose.yml
```

> `src/__init__.py` is not required: `src` is imported as a namespace package.

---

## 🔧 Changes since v2.3.0 (unreleased)

### Bug fixes

- **Retrain now re-reads data.** The loader cached data files in memory and never cleared them, so a rebuild indexed the old data until the process restarted.
- **Permission changes take effect on retrain.** `policy.json` was read only at startup. A role that lost access could still read its old index.
- **Stale index no longer survives a rebuild.** A role that ends up with no documents has no index in the new generation, so it can no longer read old data.
- **Semantic cache is scoped per role and generation.** Previously an answer cached for one role could be returned to another.
- **Semantic hits require matching entities.** Names, cities, product names, IDs and anything with a digit must match, so `Kasun` and `Amara` don't share an answer.
- **Docker deployment.** `docker-compose.yml` now passes `.env` to the container (`OLLAMAMODEL`, `OLLAMAEMBEDMODEL` and `JWT_SECRET` were missing, so the API failed at startup). The FAISS, cache and semantic paths now match the mounted volumes.

### Performance

- **Relation lookups use a hash index.** They were a linear scan of the related file for every row.
- **Indexes are loaded once per process.** They were read from disk on every request.
- **Rebuilds don't block queries.** The previous index generation serves requests until the new one is ready.

Measured loader time (`load_documents`, admin role, random data: customers = invoices ÷ 4, products = invoices ÷ 40):

| Invoices | Before | After |
|---------:|-------:|------:|
| 2,000    | 0.05 s | 0.02 s |
| 8,000    | 0.53 s | 0.09 s |
| 16,000   | 1.88 s | 0.19 s |
| 200,000  | not run (extrapolated: about 5 minutes) | 3.10 s |

The loader's output is identical to the previous version on the sample data and on a random 3,000-invoice dataset, for every role. Embedding time, which dominates a full rebuild, was not measured because Ollama was not available.

### Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `RETRIEVAL_K` | `10` | Candidates fetched from the vector index |
| `CONTEXT_TOP_N` | `3` | Reranked passages sent to the LLM |

### Known limitation

The RAG pipeline sends only `CONTEXT_TOP_N` records to the LLM. Totals, counts and averages across many records are not computed exactly and can be wrong. A deterministic aggregation path is needed for those questions.

---

## ✨ What's New in v2.3.0

### 🔗 Cross-Schema Relation Resolution
The loader now supports a `relations` block in schemas. Related records from other JSON files are automatically looked up, filtered by role policy, and merged inline into each document at index time — giving the LLM full denormalized context per chunk.

**Before (v2.0):**
```
invoice_number: INV001 | quantity: 2 | total: 500
```
**After (v2.3):**
```
invoice_number: INV001 | quantity: 2 | total: 500 | customer_id__name: Kasun | customer_id__city: Colombo | product_id__name: Laptop
```

This enables cross-table questions like:
- *"What did Kasun buy?"*
- *"Which invoices are for Laptops?"*
- *"Total sales for Colombo customers?"*

### 🧠 Smarter Semantic Cache
Semantic cache entries are now scoped per role and per index generation. A cached answer is reused only when its entity words match too: names, cities, product names, IDs and anything containing a digit. So `Kasun` and `Amara`, or `INV001` and `INV002`, never share an answer, and a staff user never receives an answer cached for an admin.

### 🔄 Cache Auto-Invalidation on Retrain
Every retrain creates a new index generation. Exact and semantic cache entries are keyed by generation, so answers from before a retrain are never served after it.

### 📁 Schema File Caching
Data and schema files are cached in memory, so relation resolution does not re-read the same file during indexing. The cache is cleared at the start of every retrain, and role policies are reloaded at the same point.

### 🔁 Recursive Relation Resolution
Relations are resolved recursively — e.g. `invoices → products → category` — with a circular reference guard to prevent infinite loops.

---

## 📋 Schema Format

### Basic Schema
```json
{
  "schema_name": "Customers Records",
  "attributes": {
    "customer_id": { "type": "string", "policy": "customer_details", "visibility": true },
    "name":        { "type": "string", "policy": "customer_details", "visibility": true },
    "city":        { "type": "string", "policy": "customer_details", "visibility": true }
  }
}
```

### Schema with Relations
```json
{
  "schema_name": "Invoices Records",
  "relations": {
    "customer_id": { "references": "customers.json", "foreign_key": "customer_id" },
    "product_id":  { "references": "products.json",  "foreign_key": "product_id"  }
  },
  "attributes": {
    "invoice_id":     { "type": "string", "policy": "sales_access", "visibility": false },
    "customer_id":    { "type": "string", "policy": "sales_access", "visibility": false },
    "product_id":     { "type": "string", "policy": "sales_access", "visibility": false },
    "invoice_number": { "type": "string", "policy": "sales_access", "visibility": true  },
    "quantity":       { "type": "float",  "policy": "sales_access", "visibility": true  },
    "total":          { "type": "float",  "policy": "sales_access", "visibility": true  }
  }
}
```

### Attribute Configuration

| Field        | Type    | Description |
|--------------|---------|-------------|
| `type`       | string  | Data type (`string`, `float`, `int`, etc.) |
| `policy`     | string  | Policy name required to access this field. Omit for universal access. |
| `visibility` | boolean | `true` = included in RAG context. `false` = stored in metadata only. |

### Relation Configuration

| Field        | Description |
|--------------|-------------|
| `references` | Filename of the related data file (e.g. `customers.json`) |
| `foreign_key`| Field name in the referenced file to match against |

> **Note:** Only fields the current role is permitted to see (per the related schema's policies) are merged in. Relation resolution is recursive and circular-reference safe.

---

## 🚀 Deployment Guide

### 1. Environment Configuration

Create a `.env` file in the project root:

```env
TITLE=DR_AIJSONA - Enterprise Edition
OLLAMA_BASE_URL=http://localhost:11434
OLLAMAMODEL=llama3
OLLAMAEMBEDMODEL=nomic-embed-text
JWT_SECRET=your_erp_jwt_signing_key
RANKERMODEL=ms-marco-MiniLM-L-12-v2
DATA_PATH=./data
SCHEMA_PATH=./schemas
POLICY_FILE=./policy.json
FAISS_BASE_PATH=./faiss_index
CACHE_PATH=./cache_data
SEMANTIC_CACHE_PATH=./semantic_cache_data
RETRIEVAL_K=10          # candidates pulled from the vector index
CONTEXT_TOP_N=3        # reranked passages sent to the LLM
```

### 2. Policy Configuration

Define roles and their permitted policies in `policy.json`:

```json
{
  "policies": {
    "inventory_access": ["staff", "manager", "admin"],
    "sales_access":     ["staff", "manager", "admin"],
    "customer_details": ["sales_rep", "manager", "admin"]
  }
}
```

A role can only see fields whose `policy` it holds. Policy changes take effect after `/retrain`, not on restart.

### 3. Build Indexes

```bash
curl -X POST http://localhost:8000/retrain \
  -H "Authorization: Bearer <ADMIN_JWT_TOKEN>"
```

- Re-reads data, schema and `policy.json` from disk
- Resolves relations and builds isolated FAISS indexes per role in a new index generation
- Switches to the new generation only after every role is built, so queries keep working during a rebuild
- Removes the previous generation's indexes and clears the exact cache. Cache entries are also keyed by generation, so old answers are never served

---

## 📡 API Endpoints

### 🔹 Ask AI

**`POST /ask`**

**Headers:**
```
Authorization: Bearer <JWT_TOKEN>
```

**Request:**
```json
{
  "question": "Which city is the customer on invoice INV002?"
}
```

**Response:**
```json
{
  "answer": "The customer on invoice INV002 is from Kandy.",
  "source": "ai_engine"
}
```

Response `source` values:

| Value            | Meaning |
|------------------|---------|
| `exact_cache`    | Returned from exact match cache (< 10ms) |
| `semantic_cache` | Returned from semantic similarity cache (< 150ms) |
| `ai_engine`      | Full RAG pipeline executed (1.5s – 3s) |

> **Note:** A semantic hit requires the same entity words as the cached question (e.g. `INV002` or `Amara` will not match an answer about `INV001` or `Kasun`).

---

### 🔹 Retrain Indexes

**`POST /retrain`** *(Admin only)*

Builds a new index generation for all roles (runs in the background) and clears the exact cache. Requests keep using the previous generation until the switch.

```bash
curl -X POST http://localhost:8000/retrain \
  -H "Authorization: Bearer <ADMIN_JWT_TOKEN>"
```

**Response:**
```json
{
  "status": "rebuild_started",
  "message": "Indexes are being rebuilt for all roles."
}
```

---

### 🔹 Health Check

**`GET /health`**

```json
{
  "status": "online",
  "model": "llama3",
  "llm_ready": true,
  "semantic_cache_loaded": true
}
```

`semantic_cache_loaded` is `true` once this worker has loaded a semantic store. Stores load on first use, so it can be `false` on a freshly started server.

---

## 🐳 Volume Mapping & Persistence

| Host Path              | Container Path              | Purpose              |
|------------------------|-----------------------------|----------------------|
| `./data`               | `/app/data`                 | Raw JSON datasets    |
| `./schemas`            | `/app/schemas`              | Schema definitions   |
| `./policy.json`        | `/app/policy.json`          | Access rules         |
| `./faiss_index`        | `/app/faiss_index`          | Role vector indexes  |
| `./cache_data`         | `/app/cache_data`           | Exact match cache    |
| `./semantic_cache_data`| `/app/semantic_cache_data`  | Semantic cache       |

The `.env` file is passed to the API container with `env_file`. It is excluded from the image, so set it on the host.

---

## 🧠 Performance Metrics

These are the response-time targets from the original release. They have not been re-measured against this revision.

| Scenario          | Logic               | Response Time (target) |
|-------------------|---------------------|------------------------|
| Exact cache hit   | Exact match         | < 10ms                 |
| Semantic cache hit| Vector similarity   | < 150ms                |
| Full RAG cycle    | PBAC + LLM          | 1.5s – 3s              |

The loader timings are in [Changes since v2.3.0](#-changes-since-v230-unreleased).

---

## 🛡️ Security Model

- **Zero Cloud Leakage** — Fully local inference via Ollama

> **Limit:** the RAG pipeline retrieves only the top `RETRIEVAL_K` candidates and sends `CONTEXT_TOP_N` of them to the LLM. Questions that need totals or counts across many records (for example, "Total sales for Colombo customers?") can't be answered reliably this way, because the model sees only a few rows.
- **Memory Isolation** — Role-based FAISS separation
- **Strict Access Control** — Policy-driven field-level visibility
- **Entity-Aware Caching** — Semantic hits require matching entity words, per role

---

## ⚙️ ERP Integration Highlights

- Uses existing ERP JWT authentication
- Maps roles directly to AI access layers
- Enables secure "Ask Your Data" feature across any JSON dataset
- Cross-table relations work for any single-key foreign key declared in a schema

---

## 🧪 Running the Tests

The tests replace Ollama, FAISS and FlashRank with small stand-ins, so they need only the lightweight dependencies. They check permissions, caching, retrain behaviour and the loader. They do not check answer quality.

```bash
pip install fastapi httpx pyjwt diskcache python-dotenv pydantic filelock langchain-core pytest
DR_REPO=/path/to/DR_AIJSONA pytest -q tests/
```

`DR_REPO` points at the repository to test. Each test copies it into a temporary directory first.

---

## 📄 License

MIT License

---

## 🤝 Contributing

Contributions and improvements are welcome!

---

## 👨‍💻 Maintainer

**Danuja Dilanka**  
Optimized for Enterprise ERP Systems  
[https://www.linkedin.com/in/danuja-dilanka/](https://www.linkedin.com/in/danuja-dilanka/)
