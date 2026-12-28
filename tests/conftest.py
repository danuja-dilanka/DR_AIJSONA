"""
Test harness for DR_AIJSONA.

Heavy dependencies (Ollama, FAISS, FlashRank) are replaced by small stand-ins so the
real loader.py / brain.py / api.py logic runs unchanged. The stand-in vector store is
keyword-based: it checks control flow and data handling, not retrieval quality.

Point DR_REPO at the repo to test (defaults to the extracted upload).
"""
import importlib
import json
import os
import pathlib
import shutil
import sys
import types

import jwt
import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

REPO = pathlib.Path(os.environ.get("DR_REPO", "/home/claude/work/src/DR_AIJSONA-main"))
SECRET = "test-secret"

# ---------------------------------------------------------------------------
# Stand-ins for Ollama / FAISS / FlashRank (installed as modules before import)
# ---------------------------------------------------------------------------

def _tokens(text):
    return {w for w in "".join(c.lower() if c.isalnum() else " " for c in text).split() if len(w) > 2}


class FakeFAISS:
    # When set, similarity_search_with_relevance_scores reports this score for every
    # stored entry, simulating a near-duplicate question (score >= SEMANTIC_THRESHOLD).
    FORCE_SCORE = None

    def __init__(self, docs):
        self.docs = list(docs)

    @classmethod
    def from_documents(cls, docs, embeddings):
        return cls(docs)

    def add_texts(self, texts, metadatas=None):
        metadatas = metadatas or [{} for _ in texts]
        for t, m in zip(texts, metadatas):
            self.docs.append(Document(page_content=t, metadata=m))

    def save_local(self, folder):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "index.faiss"), "w") as f:
            json.dump([{"c": d.page_content, "m": d.metadata} for d in self.docs], f)

    @classmethod
    def load_local(cls, folder, embeddings, allow_dangerous_deserialization=False):
        with open(os.path.join(folder, "index.faiss")) as f:
            raw = json.load(f)
        return cls([Document(page_content=x["c"], metadata=x["m"]) for x in raw])

    def as_retriever(self, search_kwargs):
        db, k = self, search_kwargs["k"]

        class _R:
            def invoke(self, query):
                q = _tokens(query)
                scored = sorted(
                    ((len(q & _tokens(d.page_content)), i, d) for i, d in enumerate(db.docs)),
                    key=lambda t: (-t[0], t[1]),
                )
                return [d for s, _, d in scored if s > 0][:k]

        return _R()

    def similarity_search_with_relevance_scores(self, query, k=1):
        score = FakeFAISS.FORCE_SCORE if FakeFAISS.FORCE_SCORE is not None else 0.0
        return [(d, score) for d in self.docs[:k]]


class FakeRanker:
    def __init__(self, model_name=None):
        pass

    def rerank(self, req):
        q = _tokens(req.query)
        out = [dict(id=p["id"], text=p["text"], score=len(q & _tokens(p["text"]))) for p in req.passages]
        return sorted(out, key=lambda r: -r["score"])


class FakeRerankRequest:
    def __init__(self, query, passages):
        self.query, self.passages = query, passages


class FakeChatOllama:
    """Runnable stand-in. Echoes the context the LLM received so tests can inspect it."""

    def __new__(cls, model=None, base_url=None, temperature=0, **kwargs):
        def run(prompt_value):
            text = prompt_value.to_string()
            ctx = text.split("Context:", 1)[1].split("Question:", 1)[0].strip()
            return "LLM_CONTEXT<<" + ctx.replace("\n\n", " || ") + ">>"
        return RunnableLambda(run)


class FakeOllamaEmbeddings:
    def __init__(self, **kwargs):
        pass


def _install_stubs():
    lc = types.ModuleType("langchain_community")
    lc_vs = types.ModuleType("langchain_community.vectorstores")
    lc_vs.FAISS = FakeFAISS
    lc.vectorstores = lc_vs
    sys.modules["langchain_community"] = lc
    sys.modules["langchain_community.vectorstores"] = lc_vs

    lo = types.ModuleType("langchain_ollama")
    lo.OllamaEmbeddings = FakeOllamaEmbeddings
    lo.ChatOllama = FakeChatOllama
    sys.modules["langchain_ollama"] = lo

    fr = types.ModuleType("flashrank")
    fr.Ranker = FakeRanker
    fr.RerankRequest = FakeRerankRequest
    sys.modules["flashrank"] = fr


_install_stubs()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _load_modules(tmp_path, monkeypatch, repo_src):
    work = tmp_path / "repo"
    shutil.copytree(repo_src, work)
    env = {
        "DATA_PATH": str(work / "data"),
        "SCHEMA_PATH": str(work / "schemas"),
        "POLICY_FILE": str(work / "policy.json"),
        "FAISS_BASE_PATH": str(tmp_path / "faiss"),
        "CACHE_PATH": str(tmp_path / "cache"),
        "SEMANTIC_CACHE_PATH": str(tmp_path / "semantic"),
        "OLLAMA_BASE_URL": "http://fake:11434",
        "OLLAMAMODEL": "fake-llm",
        "OLLAMAEMBEDMODEL": "fake-embed",
        "JWT_SECRET": SECRET,
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.syspath_prepend(str(work))
    for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[m]
    FakeFAISS.FORCE_SCORE = None
    api = importlib.import_module("src.api")
    brain = importlib.import_module("src.brain")
    return api, brain, work


@pytest.fixture
def env(tmp_path, monkeypatch):
    api, brain, work = _load_modules(tmp_path, monkeypatch, REPO)
    yield types.SimpleNamespace(api=api, brain=brain, work=work, tmp=tmp_path)
    FakeFAISS.FORCE_SCORE = None


def token(role):
    return {"Authorization": f"Bearer {jwt.encode({'role': role}, SECRET, algorithm='HS256')}"}
