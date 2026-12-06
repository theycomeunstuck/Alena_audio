"""The personal memory switch covers every derived read and write.

Real disposable PostgreSQL; models are recording fakes.
"""
import json

from fastapi.testclient import TestClient

from local_app.api import create_app
from local_app.config import Settings
from local_app.memory_service import MemoryWorker
from scripts.load_memory import ControlledRuntime
from tests.test_learner_history_export import _headers
from tests.test_memory_api_flow import InspectableRag
from tests.test_unified_memory_postgres import (
    LEARNER, TOPIC, RecordingModelCall, accounts, build_service, new_session,
    seeded_completed_session, unified_store,
)

DERIVED_TABLES = (
    "session_summary_versions", "conversation_summary_versions", "unified_conversation_chunks",
    "unified_summary_versions", "unified_processing_claims", "unified_processing_runs",
    "unified_personal_changes", "unified_academic_candidates", "memory_versions", "next_steps",
    "dialogue_catalog_scopes", "dialogue_catalog_chunks", "personal_graph_indexes",
    "personal_graph_source_embedding_cache",
)


def derived_counts(store):
    result = {}
    with store._connect() as conn, conn.cursor() as cur:
        for table in DERIVED_TABLES:
            cur.execute(f"SELECT count(*) AS n FROM teachcopilot.{table}")
            result[table] = cur.fetchone()["n"]
    return result


class FlagOffRuntime(ControlledRuntime):
    def __init__(self):
        super().__init__(0)
        self.settings = Settings(personal_memory_enabled=False)


class FailingOnceRag(InspectableRag):
    def answer(self, messages, **kwargs):
        if "Сломай ответ" in messages[-1]["content"]:
            self.calls.append((messages, kwargs))
            raise RuntimeError("synthetic generation failure")
        return super().answer(messages, **kwargs)


def jobs(store):
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT kind,status,error,result FROM teachcopilot.memory_jobs ORDER BY created_at,id")
        return [dict(row) for row in cur.fetchall()]


def test_switch_off_neither_writes_nor_serves_derived_memory(unified_store, accounts):
    store = unified_store
    runtime = FlagOffRuntime()
    client = TestClient(create_app(settings=Settings(personal_memory_enabled=False), store=store,
                                   runtime=runtime, rag_service=FailingOnceRag()))
    student = _headers(client, accounts.student, accounts.password)
    teacher = _headers(client, accounts.teacher, accounts.password)
    session_id = new_session(store, accounts)
    for index, (text, status) in enumerate((("У меня есть хомяк.", 200), ("Сломай ответ.", 502),
                                           ("Всё ещё путаю дроби.", 200))):
        response = client.post("/v1/chat/completions", headers=student, json={
            "learning_session_id": session_id, "client_message_id": f"off-{index}",
            "messages": [{"role": "user", "content": text}]})
        assert response.status_code == status, response.text
    assert not any(derived_counts(store).values()), derived_counts(store)

    completed = client.post(f"/learning-sessions/{session_id}/complete", headers=student)
    assert completed.status_code == 202, completed.text
    assert completed.json()["session_processing_status"] == "disabled"
    # Jobs queued before the switch was turned off must be cancelled, not run.
    store.enqueue_memory_job(LEARNER, TOPIC, "next_step", {"request": "Что дальше?"},
                             actor_id=accounts.teacher["id"])
    store.enqueue_memory_job(LEARNER, TOPIC, "session_process",
                             {"learning_session_id": session_id, "client_request_id": "queued-before"},
                             actor_id=accounts.teacher["id"])
    worker = MemoryWorker(store, runtime)
    while worker.run_once() is not None:
        pass
    finished = jobs(store)
    derived = [row for row in finished if row["kind"] != "chat"]
    assert {row["kind"] for row in derived} == {"memory_update", "next_step", "session_process"}
    for row in derived:
        assert row["status"] == "failed" and "personal_memory_disabled" in row["error"], row
    assert runtime.calls == []

    base = f"/learners/{LEARNER}"
    routes = [
        ("get", f"{base}/conversation-memory", student, None),
        ("get", f"{base}/conversation-catalog", student, None),
        ("post", f"{base}/conversation-catalog/reclassify", student, None),
        ("get", f"{base}/learning-sessions/{session_id}/processing-result", teacher, None),
        ("get", f"{base}/learning-sessions/{session_id}/processing-result", student, None),
        ("get", f"{base}/memory-changes", teacher, None),
        ("post", f"{base}/memory-changes/review", teacher,
         {"expected_revision": 1, "request_id": "off", "actions": [
             {"change_id": "00000000-0000-0000-0000-000000000000", "action": "revert"}]}),
        ("post", f"{base}/next-step", teacher, {"topic_id": TOPIC, "method": "tail"}),
        ("get", f"{base}/memory/diagnostics/index", teacher, None),
        ("get", f"{base}/memory/diagnostics/retrieval?q=drobi", teacher, None),
        ("post", f"{base}/memory/versions/00000000-0000-0000-0000-000000000000/confirm", teacher,
         {"expected_revision": 1}),
    ]
    for method, path, headers, body in routes:
        response = client.request(method.upper(), path, headers=headers, **({"json": body} if body else {}))
        assert response.status_code == 503, (method, path, response.status_code, response.text)
        assert response.json()["detail"] == "personal memory is disabled", (path, response.text)
    task = client.post("/task/design", headers=teacher, json={
        "learner_id": LEARNER, "topic_id": TOPIC, "next_step_id": "00000000-0000-0000-0000-000000000000"})
    assert task.status_code == 503 and task.json()["detail"] == "personal memory is disabled", task.text
    # A student may not use access errors to bypass the role check.
    assert client.get(f"{base}/memory-changes", headers=student).status_code == 403

    # The K1 archive and the plain chat history keep working.
    history = client.get(f"{base}/conversation-history", headers=student)
    assert history.status_code == 200
    assert {"У меня есть хомяк.", "Всё ещё путаю дроби."} <= {
        row["content"] for row in history.json()["messages"]}
    memory = client.get(f"{base}/memory", headers=teacher)
    assert memory.status_code == 200, memory.text
    assert memory.json()["sources"] and memory.json()["versions"] == []
    assert memory.json()["session_summaries"] is None
    assert not any(derived_counts(store).values()), derived_counts(store)


def test_switch_off_hides_previously_derived_memory(unified_store, accounts):
    store = unified_store
    service = build_service(store, accounts, model_call=RecordingModelCall())
    session_id = seeded_completed_session(store, accounts)
    processed = service.process_session(LEARNER, accounts.teacher["id"], session_id, request_id="before-off")
    assert processed["personal_changes"] and processed["academic_candidates"]
    state, context = MemoryWorker(store, object())._prepare(
        {"learner_id": LEARNER, "topic_id": TOPIC, "method": "tail"})
    snapshot = store.get_learner_memory(LEARNER, TOPIC)
    store.save_memory_version(LEARNER, TOPIC, state, context=context,
                              base_revision=snapshot["revision"], source_revision=snapshot["source_revision"])
    assert store.get_learner_memory(LEARNER, TOPIC)["versions"]
    before = derived_counts(store)

    client = TestClient(create_app(settings=Settings(personal_memory_enabled=False), store=store,
                                   runtime=FlagOffRuntime(), rag_service=InspectableRag()))
    teacher = _headers(client, accounts.teacher, accounts.password)
    assert client.get(f"/learners/{LEARNER}/memory", headers=teacher).json()["versions"] == []
    job = store.enqueue_memory_job(LEARNER, TOPIC, "session_process",
                                   {"learning_session_id": session_id, "client_request_id": "old-result"},
                                   actor_id=accounts.teacher["id"])
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""UPDATE teachcopilot.memory_jobs SET status='completed',completed_at=now(),
            result=%s WHERE id=%s""", (json.dumps({"summary": {"text": "Производная сводка"}}), job["id"]))
    status = client.get(f"/memory/jobs/{job['id']}", headers=teacher)
    assert status.status_code == 200, status.text
    assert status.json()["status"] == "completed" and "Производная сводка" not in status.text

    # The history download keeps the archive and leaves every derived part out.
    path = f"/learners/{LEARNER}/history/export"
    data = client.get(path, headers=teacher).json()
    exported, = data["sessions"]
    assert data["fast_memory"] is None and exported["transcript"]
    assert (exported["summary"], exported["personal_changes"], exported["academic_candidates"]) == (None, [], [])
    assert data["truncated"] is True and data["truncation_reasons"] == ["personal_memory_disabled"]
    markdown = client.get(path, params={"format": "md"}, headers=teacher).text
    assert "Память выключена." in markdown and "Сводка занятия" not in markdown
    assert "Учебные гипотезы" not in markdown and "хомяк" in markdown
    assert derived_counts(store) == before
