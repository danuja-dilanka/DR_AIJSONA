import os
import shutil
import asyncio
from contextlib import asynccontextmanager

import jwt
from diskcache import Cache
from filelock import FileLock
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from flashrank import RerankRequest, Ranker
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel
from dotenv import load_dotenv

from src.brain import active_version, entity_signature, get_retriever, train_all_roles

# ---------------------------------------------------------------------------
# Configuration — fail fast on missing secrets
# ---------------------------------------------------------------------------

load_dotenv()

TITLE             = os.environ.get("TITLE", "DR_AIJSONA - Enterprise Edition")
OLLAMA_BASE_URL   = os.environ["OLLAMA_BASE_URL"]
OLLAMAMODEL       = os.environ["OLLAMAMODEL"]
OLLAMAEMBEDMODEL  = os.environ["OLLAMAEMBEDMODEL"]
RANKERMODEL       = os.environ.get("RANKERMODEL", "ms-marco-MiniLM-L-12-v2")
CACHE_PATH        = os.environ.get("CACHE_PATH", "./cache_data")
SEMANTIC_CACHE_PATH = os.environ.get("SEMANTIC_CACHE_PATH", "./semantic_cache_data")
# How many reranked passages reach the LLM. Raising it helps list-style questions
# and costs more prompt tokens.
CONTEXT_TOP_N     = int(os.environ.get("CONTEXT_TOP_N", "3"))

JWT_SECRET = os.environ.get("JWT_SECRET")
if not JWT_SECRET:
    raise RuntimeError("JWT_SECRET env var must be set before starting the server.")

# ---------------------------------------------------------------------------
# App state (populated in lifespan)
# ---------------------------------------------------------------------------

class AppState:
    ranker: Ranker | None = None
    llm: ChatOllama | None = None
    embed: OllamaEmbeddings | None = None

state = AppState()
exact_cache = Cache(CACHE_PATH)

# Semantic stores in memory, keyed by (generation, role). Loaded lazily from disk.
_semantic_dbs: dict[tuple[str, str], FAISS] = {}

# ---------------------------------------------------------------------------
# Lifespan — replaces deprecated @app.on_event
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.embed   = OllamaEmbeddings(model=OLLAMAEMBEDMODEL, base_url=OLLAMA_BASE_URL)
    state.ranker  = Ranker(model_name=RANKERMODEL)
    state.llm     = ChatOllama(model=OLLAMAMODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    yield
    exact_cache.close()

app = FastAPI(title=TITLE, lifespan=lifespan)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str

# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

def get_user_role(authorization: str = Header(None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    token = authorization.removeprefix("Bearer ")
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    role = payload.get("role")
    if not role:
        raise HTTPException(status_code=401, detail="Token missing 'role' claim")
    return role

def require_admin(role: str = Depends(get_user_role)) -> str:
    if role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return role

# ---------------------------------------------------------------------------
# Semantic cache
#
# One store per (generation, role). An answer is only reused when the role matches,
# the generation matches, and the entity signature matches (same names, IDs, etc.).
# ---------------------------------------------------------------------------

SEMANTIC_THRESHOLD = 0.98


def _semantic_dir(version: str, role: str) -> str:
    return os.path.join(SEMANTIC_CACHE_PATH, version, role)


async def _load_semantic_db(version: str, role: str) -> FAISS | None:
    # Forget stores from older generations.
    for key in [k for k in _semantic_dbs if k[0] != version]:
        del _semantic_dbs[key]

    key = (version, role)
    if key in _semantic_dbs:
        return _semantic_dbs[key]

    path = _semantic_dir(version, role)
    if not os.path.exists(os.path.join(path, "index.faiss")):
        return None
    try:
        db = await asyncio.to_thread(
            FAISS.load_local, path, state.embed, allow_dangerous_deserialization=True
        )
    except Exception as exc:
        print(f"[warn] Could not load semantic cache for '{role}': {exc}")
        return None
    _semantic_dbs[key] = db
    return db


async def check_semantic_cache(question: str, role: str, version: str) -> str | None:
    if state.embed is None:
        return None
    db = await _load_semantic_db(version, role)
    if db is None:
        return None

    signature = await asyncio.to_thread(entity_signature, question)
    try:
        results = await asyncio.to_thread(db.similarity_search_with_relevance_scores, question, k=5)
    except Exception as exc:
        print(f"[warn] Semantic cache lookup failed: {exc}")
        return None

    for doc, score in results:  # sorted by score, best first
        if score < SEMANTIC_THRESHOLD:
            break
        meta = doc.metadata
        if (
            meta.get("role") == role
            and meta.get("version") == version
            and meta.get("signature") == signature
        ):
            return doc.page_content
    return None


async def update_semantic_cache(question: str, answer: str, role: str, version: str) -> None:
    """Add an answer to this role's store. The file lock makes writes from several workers safe."""
    if state.embed is None:
        return
    signature = await asyncio.to_thread(entity_signature, question)
    path = _semantic_dir(version, role)
    meta = {"question": question, "role": role, "version": version, "signature": signature}

    def write() -> FAISS:
        os.makedirs(path, exist_ok=True)
        # Lock file sits beside the store directory, not inside it.
        with FileLock(path + ".lock"):
            if os.path.exists(os.path.join(path, "index.faiss")):
                # Re-read under the lock so another worker's write is not overwritten.
                db = FAISS.load_local(path, state.embed, allow_dangerous_deserialization=True)
                db.add_texts([answer], metadatas=[meta])
            else:
                db = FAISS.from_documents([Document(page_content=answer, metadata=meta)], state.embed)
            db.save_local(path)
            return db

    try:
        db = await asyncio.to_thread(write)
        _semantic_dbs[(version, role)] = db
    except Exception as exc:
        print(f"[warn] Semantic cache update failed: {exc}")

# ---------------------------------------------------------------------------
# Core RAG logic
# ---------------------------------------------------------------------------

RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are a professional business assistant. Answer directly using only the context below.
Rules: never mention JSON, databases, or "provided data". Keep responses conversational and concise.

Context:
{context}

Question: {question}
Answer:"""
)

async def run_rag_chain(question: str, role: str) -> str:
    if state.llm is None or state.ranker is None:
        raise HTTPException(status_code=503, detail="AI engine not ready.")

    retriever = await asyncio.to_thread(get_retriever, role)
    if retriever is None:
        return "I don't have access to information for your role."

    docs = await asyncio.to_thread(retriever.invoke, question)

    if not docs:
        return "I couldn't find any relevant details in the available records."

    # Re-rank candidates and keep the best CONTEXT_TOP_N for the prompt
    passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
    rerank_results = await asyncio.to_thread(
        state.ranker.rerank,
        RerankRequest(query=question, passages=passages),
    )
    context_text = "\n\n".join(r["text"] for r in rerank_results[:CONTEXT_TOP_N])

    chain = RAG_PROMPT | state.llm | StrOutputParser()
    return await chain.ainvoke({"context": context_text, "question": question})

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

EXACT_CACHE_TTL = 1200  # seconds

@app.post("/ask")
async def ask_ai(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    role: str = Depends(get_user_role),
):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    version = await asyncio.to_thread(active_version)
    normalized = " ".join(question.lower().split())
    cache_key = f"{version}:{role}:{normalized}"

    # 1 — Exact cache (keyed by generation and role)
    cached = exact_cache.get(cache_key)
    if cached:
        return {"answer": cached, "source": "exact_cache"}

    # 2 — Semantic cache (keyed by generation, role and entity signature)
    semantic_hit = await check_semantic_cache(question, role, version)
    if semantic_hit:
        return {"answer": semantic_hit, "source": "semantic_cache"}

    # 3 — AI generation
    try:
        answer = await run_rag_chain(question, role)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Engine error: {exc}") from exc

    # Populate both caches in the background
    background_tasks.add_task(exact_cache.set, cache_key, answer, EXACT_CACHE_TTL)
    background_tasks.add_task(update_semantic_cache, question, answer, role, version)

    return {"answer": answer, "source": "ai_engine"}


def _rebuild_generation() -> None:
    """Build a new index generation, then drop caches and the old generation's stores."""
    old = active_version()
    new = train_all_roles()
    exact_cache.clear()
    if new and old and new != old:
        shutil.rmtree(os.path.join(SEMANTIC_CACHE_PATH, old), ignore_errors=True)


@app.post("/retrain")
async def retrain(
    background_tasks: BackgroundTasks,
    _role: str = Depends(require_admin),
):
    background_tasks.add_task(_rebuild_generation)
    return {"status": "rebuild_started", "message": "Indexes are being rebuilt for all roles."}


@app.get("/health")
def health():
    return {
        "status": "online",
        "model": OLLAMAMODEL,
        "llm_ready": state.llm is not None,
        "semantic_cache_loaded": bool(_semantic_dbs),
    }
