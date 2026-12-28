"""
Behavioural tests for DR_AIJSONA. Each test targets one behaviour the README promises
or that a user would rely on. Run with:  DR_REPO=<path to repo> pytest -q tests/
"""
import json

from fastapi.testclient import TestClient

from conftest import FakeFAISS, token


def _write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def _ask(client, role, question):
    r = client.post("/ask", json={"question": question}, headers=token(role))
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------------------
# 1. Loader: PBAC split per role on the shipped sample data
# ---------------------------------------------------------------------------

def test_loader_policy_split_per_role(env):
    PBACLoader = env.brain.loader.__class__
    loader = PBACLoader(str(env.work / "data"), str(env.work / "schemas"), str(env.work / "policy.json"))

    staff = [d.page_content for d in loader.load_documents("staff")]
    assert not any("Kasun" in t or "Colombo" in t for t in staff), "staff must not see customer details"
    assert any("invoice_number: INV001" in t for t in staff)

    sales = [d.page_content for d in loader.load_documents("sales_rep")]
    assert any("name: Kasun" in t for t in sales)
    assert not any("invoice_number" in t for t in sales), "sales_rep has no sales_access"

    assert loader.load_documents("public") == []


# ---------------------------------------------------------------------------
# 2. README: "/retrain clears both caches" -> answers must change after a data update
# ---------------------------------------------------------------------------

def test_retrain_invalidates_exact_cache(env):
    with TestClient(env.api.app) as client:
        q = "What is Kasun's city?"
        first = _ask(client, "admin", q)
        assert "city: Colombo" in first["answer"]

        # Data changes: Kasun moves to Galle.
        customers = json.loads((env.work / "data" / "customers.json").read_text())
        customers[0]["city"] = "Galle"
        _write_json(env.work / "data" / "customers.json", customers)

        r = client.post("/retrain", headers=token("admin"))
        assert r.status_code == 200

        after = _ask(client, "admin", q)
        assert "Galle" in after["answer"], f"stale answer served after retrain: {after}"


# ---------------------------------------------------------------------------
# 3. Security: semantic cache must not hand one role's answer to another role
# ---------------------------------------------------------------------------

def test_semantic_cache_does_not_leak_across_roles(env):
    with TestClient(env.api.app) as client:
        admin = _ask(client, "admin", "Which city is the customer for the largest order?")
        assert "Kandy" in admin["answer"], "precondition: admin answer should contain a city"

        # A near-identical question from a staff user (no customer_details access).
        FakeFAISS.FORCE_SCORE = 0.99  # what a real embedding model returns for a close paraphrase
        staff = _ask(client, "staff", "Which city is the customer for the biggest order?")

        assert "Kandy" not in staff["answer"], f"staff received admin-only customer data: {staff}"


# ---------------------------------------------------------------------------
# 4. Security: revoking a role's access must take effect on the next retrain
# ---------------------------------------------------------------------------

def test_revoked_role_loses_access_after_retrain(env):
    with TestClient(env.api.app) as client:
        env.brain.train_all_roles()
        before = _ask(client, "staff", "What is the Laptop invoice total?")
        assert "total: 15000" in before["answer"], "precondition: staff can see invoices"

        policy = json.loads((env.work / "policy.json").read_text())
        for name, roles in policy["policies"].items():
            policy["policies"][name] = [r for r in roles if r != "staff"]
        _write_json(env.work / "policy.json", policy)

        env.brain.train_all_roles()
        after = _ask(client, "staff", "What is the Mouse invoice total?")
        assert "total: 50000" not in after["answer"], f"revoked role still reads old index: {after}"
        assert "total: 15000" not in after["answer"], f"revoked role still reads old index: {after}"


# ---------------------------------------------------------------------------
# 5. Correctness: retrieval results must not be stale or cross roles in the index
#    (guards against any future regression of the fixes above)
# ---------------------------------------------------------------------------

def test_exact_cache_key_is_role_scoped(env):
    with TestClient(env.api.app) as client:
        _ask(client, "admin", "What is Kasun's city?")
        staff = _ask(client, "staff", "What is Kasun's city?")
        assert "Colombo" not in staff["answer"]


# ---------------------------------------------------------------------------
# 6. Retrain must re-read changed data files (not just clear answer caches)
# ---------------------------------------------------------------------------

def test_retrain_rereads_changed_data(env):
    with TestClient(env.api.app) as client:
        # First retrain reads the original data, as a running server would have done.
        assert client.post("/retrain", headers=token("admin")).status_code == 200

        customers = json.loads((env.work / "data" / "customers.json").read_text())
        customers[0]["city"] = "Galle"
        _write_json(env.work / "data" / "customers.json", customers)

        assert client.post("/retrain", headers=token("admin")).status_code == 200
        # A new question, so no answer cache can be involved.
        ans = _ask(client, "admin", "Which town does Kasun live in?")
        assert "Galle" in ans["answer"], f"index built from stale in-memory data: {ans}"


# ---------------------------------------------------------------------------
# 7. Semantic cache must not reuse an answer about a different entity
#    (e.g. "Kasun" vs "Amara" share all wording but not the data they refer to)
# ---------------------------------------------------------------------------

def test_semantic_cache_does_not_mix_different_entities(env):
    with TestClient(env.api.app) as client:
        kasun = _ask(client, "admin", "What did Kasun buy?")
        assert "Laptop" in kasun["answer"], "precondition"

        FakeFAISS.FORCE_SCORE = 0.99  # near-identical wording
        amara = _ask(client, "admin", "What did Amara buy?")
        assert "Mouse" in amara["answer"], f"Kasun's answer reused for Amara: {amara}"
