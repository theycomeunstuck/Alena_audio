"""Run only against an explicitly supplied isolated PostgreSQL test database."""
import os
import uuid

import psycopg2
import pytest
from psycopg2.extras import Json

from local_app.store import RevisionConflict, Store
from tests.test_personal_memory_store import OTHER_TOPIC, TOPIC, context_for, state_for


DSN = os.getenv("TEACHCOPILOT_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set TEACHCOPILOT_TEST_DSN for isolated PostgreSQL tests")


@pytest.fixture
def database(disposable_store):
    # audit F-017: guarded shared fixture (per-test disposable database).
    # The fixture itself skips when TEACHCOPILOT_TEST_DSN is unset, so importing
    # modules (e.g. test_snapshot_approval_chat.py) no longer ERROR with
    # Store(None) in parse_dsn.
    store = disposable_store
    learners = ["personal-memory-test-" + uuid.uuid4().hex for _ in range(2)]
    with store._connect() as conn, conn.cursor() as cur:
        for learner_id in learners:
            cur.execute("""INSERT INTO teachcopilot.learners(learner_id,pseudonym,grade,card)
                VALUES (%s,%s,3,%s)""", (learner_id,"Synthetic",Json({"learner_id":learner_id})))
    try:
        yield store, learners
    finally:
        with store._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM teachcopilot.learners WHERE learner_id=ANY(%s)", (learners,))


def draft(store, learner_id):
    store.add_memory_source(learner_id,TOPIC,"Math note","teacher",approved=True)
    original = store.add_memory_source(learner_id,OTHER_TOPIC,"Coding note","teacher",approved=True)
    correction = store.add_memory_source(learner_id,OTHER_TOPIC,"Coding correction","teacher",approved=True,
                                          corrects_source_id=original["source_id"])
    snapshot = store.get_learner_memory(learner_id,TOPIC,include_personal_graph_snapshot=True)
    sources = snapshot["personal_graph_sources"]
    state = state_for(sources,snapshot["source_revision"])
    state["learner_id"] = learner_id
    context = context_for(sources,[original["source_id"],correction["source_id"]])
    version = store.save_memory_version(learner_id,TOPIC,state,base_revision=snapshot["revision"],
                                         source_revision=snapshot["source_revision"],context=context)
    return snapshot,version,original,correction


@pytest.mark.parametrize("full_archive", [False,True])
def test_real_sql_approval_scope_and_cross_topic_correction_freshness(database,full_archive):
    store, learners = database
    learner = learners[0]
    snapshot, version, original, correction = draft(store,learner)
    options = {"full_archive_access":full_archive,
        "expected_archive_fingerprint":snapshot["personal_graph_snapshot_fingerprint"] if full_archive else None}
    approved = store.approve_memory_version(learner,version["id"],"teacher",snapshot["revision"],**options)
    access = approved["context"]["source_access"]
    assert set(access["source_ids"]) == ({s["source_id"] for s in snapshot["personal_graph_sources"]}
        if full_archive else {original["source_id"],correction["source_id"]})
    current = store.get_learner_memory(learner,TOPIC)
    assert not current["versions"][0]["stale"]
    assert "personal_graph_sources" not in current
    assert all(s["topic_id"] == TOPIC for s in current["sources"])
    store.add_memory_source(learner,OTHER_TOPIC,"Later note","teacher",approved=True)
    assert store.get_learner_memory(learner,TOPIC)["versions"][0]["stale"]


def test_real_sql_rejects_foreign_evidence_missing_correction_and_changed_revision(database):
    store, learners = database
    learner, other = learners
    snapshot, version, original, correction = draft(store,learner)
    foreign = store.add_memory_source(other,TOPIC,"Foreign learner","teacher",approved=True)
    context = context_for(snapshot["personal_graph_sources"],[original["source_id"]])
    with pytest.raises(ValueError,match="omit a linked correction"):
        store.save_memory_version(learner,TOPIC,version["state"],base_revision=snapshot["revision"],
                                  source_revision=snapshot["source_revision"],context=context)
    context = context_for(snapshot["personal_graph_sources"],[original["source_id"],correction["source_id"]])
    context["evidence_ids"].append(foreign["source_id"])
    with pytest.raises(ValueError,match="selected source IDs"):
        store.save_memory_version(learner,TOPIC,version["state"],base_revision=snapshot["revision"],
                                  source_revision=snapshot["source_revision"],context=context)
    store.add_memory_source(learner,OTHER_TOPIC,"New source","teacher",approved=True)
    with pytest.raises(RevisionConflict,match="no longer matches"):
        store.approve_memory_version(learner,version["id"],"teacher",snapshot["revision"])


@pytest.mark.parametrize("full_archive", [False,True])
def test_real_sql_active_chat_preserves_grant_until_session_completion(database,full_archive):
    store, learners = database
    learner = learners[0]
    snapshot, version, _, _ = draft(store,learner)
    store.approve_memory_version(learner,version["id"],"teacher",snapshot["revision"],
        full_archive_access=full_archive,
        expected_archive_fingerprint=snapshot["personal_graph_snapshot_fingerprint"] if full_archive else None)
    session = store.create_learning_session(learner,"student",TOPIC)
    store.reserve_chat_message(session["id"],learner,"turn-1","New unfinished turn","student")
    assert not store.get_learner_memory(learner,TOPIC)["versions"][0]["stale"]
    store.complete_chat_message(session["id"],"turn-1",{"answer":"Continue"})
    assert not store.get_learner_memory(learner,TOPIC)["versions"][0]["stale"]
    store.complete_learning_session(session["id"],learner,"student")
    assert store.get_learner_memory(learner,TOPIC)["versions"][0]["stale"]


def test_real_sql_method_constraint_only_accepts_local_next_step(database):
    store, learners = database
    learner = learners[0]
    job = store.enqueue_memory_job(learner,TOPIC,"next_step",method="personal_memory",provider="local")
    assert job["method"] == "personal_memory"
    for kind,provider in (("chat","local"),("memory_update","local"),("next_step","external")):
        with pytest.raises(psycopg2.errors.CheckViolation):
            with store._connect() as conn, conn.cursor() as cur:
                cur.execute("""INSERT INTO teachcopilot.memory_jobs
                    (learner_id,topic_id,actor_id,kind,method,provider,base_revision,source_revision)
                    VALUES (%s,%s,'teacher',%s,'personal_memory',%s,1,0)""", (learner,TOPIC,kind,provider))


def test_real_postgres_default_chat_uses_approved_personal_memory_and_tail_latest(disposable_store, tmp_path, monkeypatch):
    from copy import deepcopy
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import json
    import random
    import threading
    from fastapi.testclient import TestClient
    from local_app.api import create_app
    from local_app.auth import hash_password
    from local_app.config import Settings
    from local_app.memory_service import MemoryWorker
    from local_app.rag import RagService
    from pipeline.learner_context import LearnerContext
    from scripts.load_memory import ControlledRuntime

    store = disposable_store
    learner = "pm-default-chat-" + uuid.uuid4().hex[:8]
    topic = "math.g4.fractions.numerator_denominator"
    password = "Synthetic default chat password 123"
    card = {"learner_id": learner, "pseudonym": "Ника Тест", "grade": 4, "language": "russian",
            "interests": [], "rag_context": {"current_goal": {"topic_id": topic}}}
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.catalog_topics(topic_id,subject_id,grade,title,payload)
            VALUES (%s,'math',4,'Числитель и знаменатель',%s) ON CONFLICT(topic_id) DO NOTHING""",
            (topic, Json({"id": topic, "grade": 4, "title_ru": "Числитель и знаменатель", "deprecated": False})))
        cur.execute("INSERT INTO teachcopilot.learners(learner_id,pseudonym,grade,card) VALUES (%s,%s,4,%s)",
            (learner, card["pseudonym"], Json(card)))
    teacher = store.create_account(f"pm-teacher-{uuid.uuid4().hex[:8]}@synthetic.test", "Teacher",
                                   hash_password(password), "teacher")
    store.assign_learner(teacher["id"], learner)
    student = store.create_student_account(f"pm-student-{uuid.uuid4().hex[:8]}@synthetic.test", "Student",
                                           hash_password(password), learner, teacher["id"])
    source = store.add_memory_source(learner, topic, "Подсказка про пиццу из 8 кусков.", "teacher",
                                     approved=True, observed_on="2026-03-01")
    monkeypatch.setattr("pipeline.learner_context.load_learner_context",
        lambda learner_id, store=None: LearnerContext(
            learner_id=learner_id, prompt_text="", topic_ids=(topic,), grade="4"))

    class TagsHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"models": [
                {"name": "gemma4:12b", "model": "gemma4:12b", "digest": "sha256:" + "a" * 64},
                {"name": "bge-m3", "model": "bge-m3", "digest": "b" * 64},
            ]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), TagsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = Settings(ollama_url=f"http://127.0.0.1:{server.server_port}", context_tokens=16384,
                            memory_graph_channel=False,
                            personal_graph_password_file=str(tmp_path / "missing-password.txt"))

        class RecordingRuntime(ControlledRuntime):
            context_tokens = 16384
            def __init__(self):
                super().__init__(0)
                self.settings = settings
                self.prompts = []
            def chat(self, messages, response_format=None, max_output_tokens=None, **kwargs):
                fields = (response_format or {}).get("properties", {})
                if "answer" in fields and "evidence_turn_ids" not in fields:
                    self.prompts.append(deepcopy(messages))
                    return {"message": {"role": "assistant", "content": json.dumps(
                        {"answer": "Вспоминаем пиццу из 8 кусков.", "citations": []}, ensure_ascii=False)},
                        "prompt_eval_count": 120, "eval_count": 20, "done": True}
                resp = super().chat(messages, response_format=response_format,
                                    max_output_tokens=max_output_tokens, **kwargs)
                resp["done"] = True
                return resp
            def embed(self, texts):
                items = [texts] if isinstance(texts, str) else list(texts)
                vecs = []
                for text in items:
                    rng = random.Random("pm-embed:" + text)
                    raw = [rng.uniform(-1.0, 1.0) for _ in range(1024)]
                    norm = sum(v * v for v in raw) ** 0.5
                    vecs.append([v / norm for v in raw])
                return vecs
            def resolve_chat_query(self, query, history, subject_id, **kwargs):
                return {"in_scope": True, "uses_prior_context": False,
                        "uses_approved_memory": kwargs.get("approved_memory") is not None,
                        "personal_memory_recall": False, "search_query": query}

        class LocalRag(RagService):
            def search(self, *args, **kwargs):
                return []

        runtime = RecordingRuntime()
        app = create_app(settings=settings, store=store, runtime=runtime,
                         rag_service=LocalRag(store=store, runtime=runtime, settings=settings))
        browser = TestClient(app)

        def headers(account):
            resp = browser.post("/auth/login", json={"email": account["email"], "password": password})
            assert resp.status_code == 200
            return {"Authorization": "Bearer " + resp.json()["access_token"]}

        teacher_h, student_h = headers(teacher), headers(student)
        # Prepare and approve only a personal_memory version (teacher default).
        queued = browser.post(f"/learners/{learner}/next-step", headers=teacher_h,
                              json={"topic_id": topic, "method": "personal_memory"})
        assert queued.status_code == 202
        finished = MemoryWorker(store, runtime).run_once()
        assert finished["status"] == "completed", finished.get("error")
        pm_version_id = finished["result"]["memory_version_id"]
        confirm = browser.post(f"/learners/{learner}/memory/versions/{pm_version_id}/confirm",
                               headers=teacher_h, json={"expected_revision": store.get_revision(learner)})
        assert confirm.status_code == 200, confirm.text

        session_id = browser.post(f"/learners/{learner}/learning-sessions", headers=student_h,
                                  json={"topic_id": topic}).json()["learning_session_id"]
        chat_resp = browser.post("/v1/chat/completions", headers=student_h, json={
            "learning_session_id": session_id, "client_message_id": "pm-default-1",
            "messages": [{"role": "user", "content": "Продолжим дроби?"}],
        })
        assert chat_resp.status_code == 200, chat_resp.text
        assert chat_resp.json()["memory_version_id"] == pm_version_id
        assert "memory_method" not in chat_resp.json()
        system_prompt = runtime.prompts[-1][0]["content"]
        assert "<approved_memory_untrusted>" in system_prompt
        approved_block = system_prompt.split("<approved_memory_untrusted>\n", 1)[1].split(
            "\n</approved_memory_untrusted>", 1)[0]
        assert "Подсказка про пиццу из 8 кусков." in approved_block

        # A teacher correction withholds the unreviewed memory without returning 409.
        corr = browser.post(f"/learners/{learner}/memory/sources/{source['id']}/corrections",
                            headers=teacher_h,
                            json={"text": "Пиццу разбирали вместе с учителем.",
                                  "expected_revision": store.get_revision(learner),
                                  "expected_source_revision": store.get_learner_source_revision(learner),
                                  "client_correction_id": "pm-corr-1"})
        assert corr.status_code == 202
        withheld_resp = browser.post("/v1/chat/completions", headers=student_h, json={
            "learning_session_id": session_id, "client_message_id": "pm-default-2",
            "messages": [{"role": "user", "content": "Помнишь про пиццу?"}],
        })
        assert withheld_resp.status_code == 200, withheld_resp.text
        assert withheld_resp.json()["memory_version_id"] is None
        assert "<approved_memory_untrusted>" not in runtime.prompts[-1][0]["content"]

        # Approving a tail version after the correction makes tail the latest approved memory.
        tail_job = browser.post(f"/learners/{learner}/next-step", headers=teacher_h,
                                json={"topic_id": topic, "method": "tail"})
        assert tail_job.status_code == 202
        tail_done = MemoryWorker(store, runtime).run_once()
        assert tail_done["status"] == "completed", tail_done.get("error")
        tail_version_id = tail_done["result"]["memory_version_id"]
        assert browser.post(f"/learners/{learner}/memory/versions/{tail_version_id}/confirm",
                            headers=teacher_h,
                            json={"expected_revision": store.get_revision(learner)}).status_code == 200
        tail_chat = browser.post("/v1/chat/completions", headers=student_h, json={
            "learning_session_id": session_id, "client_message_id": "pm-default-3",
            "messages": [{"role": "user", "content": "А что уточнил учитель?"}],
        })
        assert tail_chat.status_code == 200, tail_chat.text
        assert tail_chat.json()["memory_version_id"] == tail_version_id
        assert "Пиццу разбирали вместе с учителем." in runtime.prompts[-1][0]["content"]
    finally:
        server.shutdown()
        server.server_close()
