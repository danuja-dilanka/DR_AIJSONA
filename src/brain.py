import json
import os
import re
import shutil
import threading
import uuid

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv

from src.loader import PBACLoader

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

DATA_PATH       = os.environ.get("DATA_PATH", "./data")
SCHEMA_PATH     = os.environ.get("SCHEMA_PATH", "./schemas")
POLICY_FILE     = os.environ.get("POLICY_FILE", "./policy.json")
FAISS_BASE_PATH = os.environ.get("FAISS_BASE_PATH", "./faiss_indexes")
OLLAMA_BASE_URL = os.environ["OLLAMA_BASE_URL"]
OLLAMAEMBEDMODEL = os.environ.get("OLLAMAEMBEDMODEL", "nomic-embed-text")
RETRIEVAL_K     = int(os.environ.get("RETRIEVAL_K", "10"))

embeddings = OllamaEmbeddings(model=OLLAMAEMBEDMODEL, base_url=OLLAMA_BASE_URL)
loader     = PBACLoader(DATA_PATH, SCHEMA_PATH, POLICY_FILE)

# ---------------------------------------------------------------------------
# Index generations
#
# Every rebuild writes all role indexes into a new directory
#   <FAISS_BASE_PATH>/<generation>/<role>/
# and only then points the version file at it. Readers never see a half-written
# generation, and roles that lost access simply have no directory in the new one.
# Every worker process checks the version file, so they all move together.
# ---------------------------------------------------------------------------

VERSION_FILE = os.path.join(FAISS_BASE_PATH, "current_version.json")

_lock = threading.RLock()        # guards the in-process cache; held only briefly
_train_lock = threading.Lock()   # one rebuild at a time; does NOT block /ask
_active = {"version": None, "retrievers": {}, "vocab": None}


def _new_generation_id() -> str:
    return uuid.uuid4().hex


def _read_version() -> str | None:
    try:
        with open(VERSION_FILE, "r") as f:
            return json.load(f)["version"]
    except (OSError, ValueError, KeyError):
        return None


def _write_version(version: str) -> None:
    os.makedirs(FAISS_BASE_PATH, exist_ok=True)
    tmp = VERSION_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"version": version}, f)
    os.replace(tmp, VERSION_FILE)  # atomic switch


def _role_dir(version: str, role: str) -> str:
    return os.path.join(FAISS_BASE_PATH, version, role)


def _sync_active() -> str:
    """
    Return the generation being served, creating one if none exists yet, and drop
    in-process caches whenever the generation has changed on disk.
    """
    with _lock:
        version = _read_version()
        if version is None:
            version = _new_generation_id()
            _write_version(version)
        if _active["version"] != version:
            loader.clear_cache()  # re-read data files for the new generation
            _active.update(version=version, retrievers={}, vocab=None)
        return version


def active_version() -> str:
    """Id of the index generation currently served. Changes on every successful rebuild."""
    return _sync_active()


# ---------------------------------------------------------------------------
# Index build / load
# ---------------------------------------------------------------------------

def _build_role(version: str, role: str) -> FAISS | None:
    """Build the index for *role* inside *version*. Returns None if the role has no documents."""
    documents = loader.load_documents(role)
    if not documents:
        print(f"[brain] No documents for role '{role}'. No index written.")
        return None

    vector_db = FAISS.from_documents(documents, embeddings)
    index_dir = _role_dir(version, role)
    os.makedirs(index_dir, exist_ok=True)
    vector_db.save_local(index_dir)
    print(f"[brain] Index built for role '{role}' ({len(documents)} docs).")
    return vector_db


def _load_role(version: str, role: str) -> FAISS | None:
    index_dir = _role_dir(version, role)
    if not os.path.exists(os.path.join(index_dir, "index.faiss")):
        return None
    try:
        return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    except Exception as exc:
        print(f"[brain] Failed to load index for role '{role}': {exc}")
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_retriever(role: str):
    """
    Return a retriever for *role* from the active generation.

    Indexes are loaded once per process and reused until the generation changes.
    Returns None if the role has no documents.
    """
    with _lock:
        version = _sync_active()
        if role not in _active["retrievers"]:
            db = _load_role(version, role)
            if db is None:
                db = _build_role(version, role)
            _active["retrievers"][role] = db  # None is cached too, so empty roles don't rebuild per request
        db = _active["retrievers"][role]

    if db is None:
        return None
    return db.as_retriever(search_kwargs={"k": RETRIEVAL_K})


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def entity_signature(question: str) -> str:
    """
    The entity words in a question: any token that appears in the data, or contains a digit.

    Two questions may share a semantic-cache answer only when their signatures match.
    That stops "Kasun" and "Amara" (or INV001 and INV002) from sharing an answer even
    when the rest of the wording is nearly identical.
    """
    with _lock:
        _sync_active()
        if _active["vocab"] is None:
            _active["vocab"] = loader.vocabulary()
        vocab = _active["vocab"]
    tokens = _TOKEN_RE.findall(question.lower())
    entities = sorted({t for t in tokens if t in vocab or any(c.isdigit() for c in t)})
    return " ".join(entities)


def train_all_roles() -> str | None:
    """
    Build a new index generation for every role in the policy file and switch to it.
    The previous generation keeps serving until the switch. Returns the new id, or None.
    """
    if not os.path.exists(POLICY_FILE):
        print(f"[brain] Policy file not found: {POLICY_FILE}")
        return None

    with open(POLICY_FILE, "r") as f:
        policies = json.load(f).get("policies", {})

    # Collect all roles mentioned in policy values, always include "public"
    all_roles: set[str] = {"public"}
    for roles_list in policies.values():
        all_roles.update(roles_list)

    print(f"[brain] Starting retrain for roles: {sorted(all_roles)}")

    with _train_lock:
        old_version = _read_version()
        loader.clear_cache()  # pick up changed data and schema files
        new_version = _new_generation_id()
        os.makedirs(_role_dir(new_version, ""), exist_ok=True)
        for role in sorted(all_roles):
            _build_role(new_version, role)   # long-running; /ask keeps using the old generation
        _write_version(new_version)          # the switch
        _sync_active()

    if old_version and old_version != new_version:
        shutil.rmtree(os.path.join(FAISS_BASE_PATH, old_version), ignore_errors=True)

    print("[brain] Retrain complete.")
    return new_version
