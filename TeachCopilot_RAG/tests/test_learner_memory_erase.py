import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import sqlite3
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from psycopg2.errors import ForeignKeyViolation

from local_app.api import create_app
from local_app.auth import hash_session_token, session_expiry
from local_app.chat_response_journal import ChatResponseJournal
from local_app.conversation_retrieval import retrieve_conversation_context
from local_app.memory_ported.personal_memory_lab.archive import Archive
from local_app.memory_ported.personal_memory_lab.backends import scope
from local_app.memory_response_journal import MemoryResponseJournal, ResponseJournalError, database_fingerprint
from local_app import dialogue_catalog, hierarchical_memory, personal_graph_index, session_summaries, unified_memory_recall
from local_app.memory_epoch import MemoryErasedDuringProcessing
from local_app.memory_ported.personal_memory_lab.backends import GraphitiAdapter
from local_app.memory_service import MemoryWorker
from local_app.memory_store import _GRAPH_ARCHIVE_TABLES, _MEMORY_ERASE_TABLES
from local_app.unified_memory import UnifiedMemoryService
from local_app.unified_memory_processing import EXTRACT_PROMPT, SUMMARY_CHUNK_PROMPT, SUMMARY_REDUCE_PROMPT
from local_app.unified_memory_recall import CHUNK_RECIPE, prewarm_conversation_session, recall_own_conversation
from test_dialogue_catalog_postgres import classifier_for
from test_unified_memory_postgres import FakeRuntime, RecordingModelCall


LEARNER = "erase-first"
OTHER = "erase-second"
CHILD_TEXT = "Synthetic child text"

# Seed the real constraints, including references between artifacts.
ROWS = {
    "teachcopilot.learning_sessions": ("id, learner_id, actor_id, topic_id", "s, l, a, 'math'"),
    "teachcopilot.memory_sources": (
        "id, learner_id, actor_id, topic_id, learning_session_id, author_role, content",
        "m, l, a, 'math', s, 'student', t"),
    "teachcopilot.learning_messages": (
        "learning_session_id, learner_id, client_message_id, source_id, content_hash",
        "s, l, 'request', m, 'hash'"),
    "teachcopilot.memory_jobs": (
        "id, learner_id, topic_id, actor_id, kind, base_revision, source_revision",
        "j, l, 'math', a, 'chat', 1, 0"),
    "teachcopilot.memory_versions": (
        "id, learner_id, topic_id, base_revision, source_revision, state, job_id",
        "v, l, 'math', 1, 0, '{}', j"),
    "teachcopilot.next_steps": (
        "learner_id, topic_id, base_revision, source_revision, method, result, memory_version_id, job_id",
        "l, 'math', 1, 0, 'tail', '{}', v, j"),
    "teachcopilot.session_summary_versions": (
        "learner_id, kind, learning_session_id, scope_fingerprint, input_fingerprint, algorithm, payload",
        "l, 'session', s, 'scope', 'input', 'recipe', '{}'"),
    "teachcopilot.conversation_summary_versions": (
        "learner_id, actor_id, kind, scope_fingerprint, input_fingerprint, algorithm, source_watermark, payload",
        "l, a::uuid, 'rolling7', 'scope', 'input', 'recipe', 1, '{}'"),
    "teachcopilot.daily_checkins": (
        "id, learner_id, actor_id, activity_date, learning_timezone, origin_learning_session_id,"
        " question, question_version",
        "c, l, a, CURRENT_DATE, 'UTC', s, 'Question', '1'"),
    "teachcopilot.daily_checkin_events": (
        "checkin_id, learner_id, event_type, source_id", "c, l, 'offered', m"),
    "teachcopilot.dialogue_catalog_scopes": ("learner_id, actor_id, generation, state", "l, a, 1, 'pending'"),
    "teachcopilot.dialogue_catalog_chunks": (
        "learner_id, actor_id, generation, chunk_id, text_sha256, source_ids, source_spans,"
        " activity_days, labels, topic_scores",
        "l, a, 1, 'chunk', 'hash', ARRAY[m], '{}', '{}', '{}', '{}'"),
    "teachcopilot.unified_lessons": (
        "id, learner_id, topic_id, minutes, lesson_text, validation, request_id, created_by",
        "e, l, 'math', 10, t, '{}', 'lesson', a"),
    "teachcopilot.unified_lesson_states": ("learning_session_id, learner_id, lesson_id", "s, l, e"),
    "teachcopilot.unified_lesson_assignments": (
        "learner_id, lesson_id, lesson_revision, learning_session_id, assigned_by, request_id",
        "l, e, 1, s, a, 'assignment'"),
    "teachcopilot.unified_personal_changes": (
        "learner_id, session_id, run_id, category, operation, value, scope, status",
        "l, s, r, 'interest', 'add', t, 'durable', 'applied'"),
    "teachcopilot.unified_academic_candidates": (
        "learner_id, session_id, run_id, category, proposed_value",
        "l, s, r, 'knowledge_observation', to_jsonb(t)"),
    "teachcopilot.unified_processing_runs": (
        "id, learner_id, session_id, status, source_fingerprint, prompt_recipe, model_identity, request_id",
        "r, l, s, 'completed', 'source', 'recipe', 'model', 'run'"),
    "teachcopilot.unified_processing_claims": (
        "learner_id, session_id, source_fingerprint, prompt_recipe, model_identity, claimed_by, lease_expires_at",
        "l, s, 'source', 'recipe', 'model', a, now()"),
    "teachcopilot.unified_summary_versions": (
        "learner_id, session_id, run_id, input_fingerprint, text", "l, s, r, 'input', t"),
    "teachcopilot.unified_conversation_chunks": (
        "learner_id, actor_id, chunk_key, chunk_recipe, session_id, chunk_index, chunk_start, chunk_end,"
        " text, source_ids, spans, search_document, embedding",
        "l, a, 'chunk', 'recipe', s, 0, 0, 1, t, '[]', '[]', to_tsvector(t), b"),
    "teachcopilot.unified_conversation_chunk_sessions": (
        "learner_id, actor_id, chunk_recipe, session_key, fingerprint, chunk_count",
        "l, a, 'recipe', s::text, 'fingerprint', 1"),
    "teachcopilot.personal_graph_indexes": (
        "run_id, database_identity, learner_id, snapshot_fingerprint, lessons_hash,"
        " config_fingerprint, state, job_id",
        "g, d, l, 'snapshot', 'lessons', 'config', 'ready', j::text"),
    "teachcopilot.personal_graph_source_embedding_cache": (
        "learner_id, model_identity_digest, text_sha256, embedding", "l, 'model', 'hash', b"),
    "nirs_personal_memory.lessons": (
        "run_id, learner_id, lesson_id, observed_on, content, content_hash",
        "g, l, 'lesson', CURRENT_DATE, to_jsonb(t), 'hash'"),
    "nirs_personal_memory.turns": ("run_id, learner_id, lesson_id, turn_id, position", "g, l, 'lesson', 'turn', 1"),
    "nirs_personal_memory.source_chunks": (
        "run_id, learner_id, lesson_id, chunk_id, position, content, content_hash, embedding",
        "g, l, 'lesson', 'chunk', 1, to_jsonb(t), 'hash', b"),
    "nirs_personal_memory.index_jobs": (
        "run_id, learner_id, lesson_id, backend, state", "g, l, 'lesson', 'graphiti', 'complete'"),
}


def seed_memory(store, learner, actor):
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.learners (learner_id,pseudonym,grade,card)
            VALUES (%s,%s,4,jsonb_build_object('learner_id', %s::text))""", (learner, learner, learner))
        cur.execute("""CREATE TEMP TABLE seed ON COMMIT DROP AS SELECT
            %s::text l, %s::text a, %s::text t, %s::text g, %s::text d,
            gen_random_uuid() s, gen_random_uuid()::text m, gen_random_uuid() j,
            gen_random_uuid() v, gen_random_uuid() c, gen_random_uuid() e, gen_random_uuid() r,
            (ARRAY[1] || array_fill(0, ARRAY[1023]))::vector b""",
            (learner, str(actor), CHILD_TEXT, "app-index-" + learner, database_fingerprint(store.dsn)))
        for table, (columns, values) in ROWS.items():
            cur.execute(f"INSERT INTO {table} ({columns}) SELECT {values} FROM seed")
        cur.execute("SELECT j::text FROM seed")
        return cur.fetchone()["j"]


def counts(store, learner):
    result = {}
    with store._connect() as conn, conn.cursor() as cur:
        for schema, tables in (("teachcopilot", _MEMORY_ERASE_TABLES), ("nirs_personal_memory", _GRAPH_ARCHIVE_TABLES)):
            for table in tables:
                cur.execute(f"SELECT count(*) FROM {schema}.{table} WHERE learner_id=%s", (learner,))
                key = table if schema == "teachcopilot" else f"{schema}.{table}"
                result[key] = cur.fetchone()["count"]
    return result


@pytest.fixture
def erasure(disposable_store, tmp_path):
    store = disposable_store
    actor_ids = {
        role: store.create_account(f"{role}@synthetic.test", role, "unused", db_role)["id"]
        for role, db_role in (("teacher", "teacher"), ("student", "student"),
                              ("outsider", "teacher"), ("admin", "admin"))
    }
    for role, actor in actor_ids.items():
        store.create_session(actor, hash_session_token(role), session_expiry(hours=1))
    Archive(store.dsn).initialize()
    job = seed_memory(store, LEARNER, actor_ids["student"])
    other_job = seed_memory(store, OTHER, actor_ids["teacher"])
    store.assign_learner(actor_ids["student"], LEARNER, relationship="student")
    store.assign_learner(actor_ids["teacher"], LEARNER)
    identity = database_fingerprint(store.dsn)
    chat_path = tmp_path / "chat-responses.sqlite3"
    chat = ChatResponseJournal(chat_path, identity)
    worker = MemoryResponseJournal(tmp_path / "configured-worker.sqlite3", identity)
    for learner, job_id, journal in ((LEARNER, job, chat), (OTHER, other_job, chat),
                                    (LEARNER, job, ChatResponseJournal(chat_path, "different-db"))):
        request = journal.begin_request(actor_id=str(actor_ids["teacher"]), learner_id=learner, job_id=job_id)
        call = journal.prepare(request_id=request, purpose="test", backend="fake")
        journal.record(call, outcome="returned", raw_response=CHILD_TEXT)
    for job_id in (job, other_job):
        call = worker.prepare(job_id=job_id, worker_id="test", purpose="test", call_index=1)
        worker.record(call, outcome="returned", raw_response=CHILD_TEXT)
    settings = SimpleNamespace(database_url=store.dsn, memory_response_journal_path=str(worker.path))
    app = create_app(settings=settings, store=store,
                     runtime=object(), rag_service=object(), chat_response_journal=chat)
    return SimpleNamespace(store=store, client=TestClient(app), actors=actor_ids, chat=chat, worker=worker,
                           other_job=other_job, settings=settings)


def erase(erasure, role="teacher", confirmation=LEARNER, full=False):
    return erasure.client.post(f"/learners/{LEARNER}/memory/erase",
        headers={"Authorization": f"Bearer {role}"}, json={"confirm_learner_id": confirmation, "full": full})


def test_learner_routes_distinguish_full_erasure_from_missing_assignment(erasure):
    with erasure.store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM teachcopilot.learning_sessions WHERE learner_id=%s", (LEARNER,))
        session_id = cur.fetchone()["id"]
    routes = ("", "/fast-memory", "/memory-changes", "/history/export",
              "/memory/recall?q=хоккей", "/previous-lesson", "/learning-sessions",
              "/learning-sessions/current", f"/learning-sessions/{session_id}/history")
    for role in ("outsider", "admin"):
        for route in routes:
            if role == "admin" and route == "/history/export":
                continue  # Export already grants admins global access.
            response = erasure.client.get(f"/learners/{LEARNER}{route}",
                                          headers={"Authorization": f"Bearer {role}"})
            assert response.status_code == 403, (role, route, response.text)

    erased = erase(erasure, full=True)
    assert erased.status_code == 200 and erased.json()["deleted"]["learners"] == 1
    responses = {(role, route): erasure.client.get(f"/learners/{LEARNER}{route}",
                                                   headers={"Authorization": f"Bearer {role}"})
                 for role in ("teacher", "admin") for route in routes}
    assert {(role, route): (response.status_code, response.json().get("detail"))
            for (role, route), response in responses.items()} == dict.fromkeys(
                responses, (404, "ученик не найден"))
    for route in routes:
        response = erasure.client.get(f"/learners/{LEARNER}{route}",
                                      headers={"Authorization": "Bearer outsider"})
        assert response.status_code == 403, (route, response.text)


def test_erase_learner_memory_permissions_and_counts(erasure, monkeypatch, caplog):
    deleted_groups = []
    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver",
                        lambda settings: FakeGraphDriver(deleted_groups), raising=False)
    original = counts(erasure.store, LEARNER)
    other = counts(erasure.store, OTHER)
    card = erasure.store.get_card(LEARNER)
    assert {key for key, value in original.items() if value == 1} == {
        table.removeprefix("teachcopilot.") for table in ROWS}
    assert set(original.values()) <= {0, 1}
    assert erase(erasure, "student").status_code == 403
    assert erase(erasure, "outsider").status_code == 403
    assert erase(erasure, confirmation=OTHER).status_code == 422
    assert counts(erasure.store, LEARNER) == original

    with caplog.at_level(logging.WARNING, logger="teachcopilot"):
        response = erase(erasure)
    assert response.status_code == 200, response.text
    result = response.json()
    assert {table: result["deleted"][table] for table in original} == original
    assert result["deleted"]["learners"] == 0
    assert result["chat_journal"] == {"status": "purged", "requests": 1, "calls": 1, "outcomes": 1}
    assert result["memory_journal"]["calls"] == 1
    assert result["neo4j"]["status"] == "purged"
    assert deleted_groups == [scope("app-index-" + LEARNER, LEARNER)]
    assert counts(erasure.store, LEARNER) == dict.fromkeys(original, 0)
    assert counts(erasure.store, OTHER) == other
    assert erasure.store.get_card(LEARNER) == card
    assert erasure.store.authorize_learner_access(erasure.actors["student"], LEARNER)
    assert [row["learner_id"] for row in erasure.chat.list_calls()] == [OTHER]
    assert len(ChatResponseJournal(erasure.chat.path, "different-db").list_calls()) == 1
    assert [row["job_id"] for row in erasure.worker.list_calls()] == [erasure.other_job]
    assert "learner_memory_erased" in caplog.text
    assert CHILD_TEXT not in caplog.text
    with sqlite3.connect(erasure.chat.path) as conn, pytest.raises(sqlite3.IntegrityError, match="immutable"):
        conn.execute("DELETE FROM requests")

    repeated = erase(erasure)
    assert repeated.status_code == 200
    assert set(repeated.json()["deleted"].values()) == {0}
    assert repeated.json()["neo4j"]["status"] == "no_groups"


def test_full_erase_commits_when_graph_is_down(erasure, monkeypatch):
    def offline(settings):
        raise OSError("graph unavailable")

    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver", offline, raising=False)
    other = counts(erasure.store, OTHER)
    with erasure.store._connect() as conn, conn.cursor() as cur:
        for learner in (LEARNER, OTHER):
            cur.execute("""INSERT INTO teachcopilot.source_snapshots
                (source_kind,source_key,source_version,source_file,payload)
                VALUES ('learner_card',%s,'version','test.json',jsonb_build_object('learner_id', %s::text))""",
                (learner, learner))
        cur.execute("""INSERT INTO teachcopilot.save_operations (operation_id,actor_id,result)
            VALUES ('save','teacher',jsonb_build_array(jsonb_build_object('learner_id', %s::text),
                                                      jsonb_build_object('learner_id', %s::text)))""",
            (LEARNER, OTHER))
    response = erase(erasure, "admin", full=True)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["deleted"]["learners"] == 1
    assert result["deleted"]["account_learners"] == 2
    assert result["deleted"]["source_snapshots"] == 1
    assert result["neo4j"]["status"] == "failed"
    assert result["neo4j"]["failed_group_ids"] == [scope("app-index-" + LEARNER, LEARNER)]
    assert not any(counts(erasure.store, LEARNER).values())
    assert counts(erasure.store, OTHER) == other
    assert erasure.store.get_card(LEARNER) is None
    assert erasure.store.get_account(account_id=erasure.actors["student"]) is not None
    with erasure.store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT source_key FROM teachcopilot.source_snapshots")
        assert [row["source_key"] for row in cur.fetchall()] == [OTHER]
        cur.execute("SELECT result FROM teachcopilot.save_operations WHERE operation_id='save'")
        assert cur.fetchone()["result"] == [{"learner_id": OTHER}]

    deleted_groups = []
    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver",
                        lambda settings: FakeGraphDriver(deleted_groups))
    retry = erase(erasure, "admin", full=True)
    assert retry.status_code == 200, retry.text
    assert retry.json()["neo4j"]["status"] == "purged"
    assert deleted_groups == [scope("app-index-" + LEARNER, LEARNER)]


def test_missing_configured_worker_journal_is_reported(erasure, monkeypatch, tmp_path):
    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver", lambda settings: FakeGraphDriver([]))
    erasure.settings.memory_response_journal_path = str(tmp_path / "missing.sqlite3")
    response = erase(erasure)
    assert response.status_code == 200, response.text
    assert response.json()["memory_journal"]["status"] == "not_found"
    assert len(erasure.worker.list_calls()) == 2


def test_missing_worker_journal_can_be_purged_when_restored(erasure, monkeypatch, tmp_path):
    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver", lambda settings: FakeGraphDriver([]))
    moved = erasure.worker.path.rename(tmp_path / "offline.sqlite3")
    response = erase(erasure)
    assert response.status_code == 200, response.text
    assert response.json()["memory_journal"]["status"] == "not_found"
    moved.rename(erasure.worker.path)

    retry = erase(erasure)
    assert retry.status_code == 200, retry.text
    assert retry.json()["memory_journal"]["status"] == "purged"
    assert [row["job_id"] for row in erasure.worker.list_calls()] == [erasure.other_job]


def test_retry_erasure_uses_recorded_paths_and_preserves_new_chat(erasure, monkeypatch, tmp_path, capsys):
    from scripts.manage_local import run

    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver", lambda settings: FakeGraphDriver([]))

    def unavailable(*args, **kwargs):
        raise ResponseJournalError("journal busy")

    with monkeypatch.context() as unavailable_journals:
        unavailable_journals.setattr(MemoryResponseJournal, "purge_jobs", unavailable)
        unavailable_journals.setattr(ChatResponseJournal, "purge_learner", unavailable)
        response = erase(erasure)
        assert response.status_code == 200, response.text
        assert response.json()["memory_journal"]["status"] == "failed"
        assert response.json()["chat_journal"]["status"] == "failed"
    request = erasure.chat.begin_request(actor_id=str(erasure.actors["student"]), learner_id=LEARNER)
    call = erasure.chat.prepare(request_id=request, purpose="test", backend="fake")
    erasure.chat.record(call, outcome="returned", raw_response="new chat")
    monkeypatch.setenv("LOCAL_MEMORY_RESPONSE_JOURNAL", str(tmp_path / "different-worker.sqlite3"))
    assert run(["retry-memory-erasure", "--dsn", erasure.store.dsn]) == 0
    assert '"status": "purged"' in capsys.readouterr().out
    assert [row["job_id"] for row in erasure.worker.list_calls()] == [erasure.other_job]
    assert {row["request_id"] for row in erasure.chat.list_calls() if row["learner_id"] == LEARNER} == {request}


def test_learner_cascade_exceptions(erasure):
    with pytest.raises(ForeignKeyViolation):
        with erasure.store._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM teachcopilot.learners WHERE learner_id=%s", (LEARNER,))
    retained = counts(erasure.store, LEARNER)
    assert all(retained[table.removeprefix("teachcopilot.")] == 1 for table in ROWS)

    # Immediate references among independently cascading tables can block a
    # direct card deletion. Remove those dependants first to audit the rest.
    with erasure.store._connect() as conn, conn.cursor() as cur:
        for table in ("daily_checkin_events", "daily_checkins", "learning_messages", "next_steps", "memory_versions"):
            cur.execute(f"DELETE FROM teachcopilot.{table} WHERE learner_id=%s", (LEARNER,))
        cur.execute("DELETE FROM teachcopilot.learners WHERE learner_id=%s", (LEARNER,))
    assert {table for table, count in counts(erasure.store, LEARNER).items() if count} == {
        "personal_graph_indexes", "personal_graph_source_embedding_cache",
        "nirs_personal_memory.lessons", "nirs_personal_memory.turns",
        "nirs_personal_memory.source_chunks", "nirs_personal_memory.index_jobs",
    }


def test_erase_without_optional_graph_archive(disposable_store):
    store = disposable_store
    actor = store.create_account("admin@synthetic.test", "admin", "unused", "admin")["id"]
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.learners (learner_id,pseudonym,grade,card)
            VALUES (%s,%s,4,'{}')""", (LEARNER, LEARNER))
    with pytest.raises(ValueError, match="full must be a boolean"):
        store.erase_learner_memory(LEARNER, actor, confirm_learner_id=LEARNER, full="false")
    result = store.erase_learner_memory(LEARNER, actor, confirm_learner_id=LEARNER)
    assert set(result["deleted"].values()) == {0}
    assert result["graph_run_ids"] == result["memory_job_ids"] == []


def test_erase_redacts_learner_proposal_snapshots(erasure, monkeypatch):
    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver",
                        lambda settings: FakeGraphDriver([]), raising=False)
    for batch_id, learners in (("single", [LEARNER]), ("shared", [LEARNER, OTHER])):
        erasure.store.create_proposal(batch_id, actor_id=erasure.actors["teacher"],
            base_revisions=dict.fromkeys(learners, 1),
            proposed_cards={learner: {"learner_id": learner} for learner in learners},
            metadata={"notes": CHILD_TEXT, "learner_ids": learners,
                      "memory_sources": {learner: {"text": learner} for learner in learners}})
    response = erase(erasure)
    assert response.status_code == 200, response.text
    assert response.json()["deleted"]["proposal_batch_cards"] == 2
    assert response.json()["deleted"]["proposal_batches"] == 1
    assert erasure.store.get_proposal("single") is None
    shared = erasure.store.get_proposal("shared")
    assert [card["learner_id"] for card in shared["cards"]] == [OTHER]
    assert shared["metadata"] == {"learner_ids": [OTHER], "memory_sources": {OTHER: {"text": OTHER}}}


class FakeGraphDriver:
    def __init__(self, deleted_groups):
        self.deleted_groups = deleted_groups

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def execute_query(self, query, *, group_id, **kwargs):
        assert "MATCH (node {group_id: $group_id})" in query
        assert "DETACH DELETE node" in query
        self.deleted_groups.append(group_id)


def test_purge_personal_graph_groups_uses_exact_run_scope(monkeypatch):
    deleted_groups = []
    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver",
                        lambda settings: FakeGraphDriver(deleted_groups), raising=False)
    result = personal_graph_index.purge_personal_graph_groups(object(), LEARNER, ["old", "new", "new"])
    assert result == {"status": "purged", "groups": 2, "failed_group_ids": []}
    assert deleted_groups == [scope("new", LEARNER), scope("old", LEARNER)]


def _session(erasure):
    store = erasure.store
    student = erasure.actors["student"]
    session_id = str(store.create_learning_session(LEARNER, student, "math", client_session_id="race")["id"])
    store.reserve_chat_message(session_id, LEARNER, "race", CHILD_TEXT, student)
    store.complete_chat_message(session_id, "race", "The corresponding answer")
    store.complete_learning_session(session_id, LEARNER, student)
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE learner_id=%s AND kind='memory_update'", (LEARNER,))
    return session_id


def _process_job(erasure, session_id):
    return erasure.store.enqueue_memory_job(LEARNER, "math", "session_process",
        {"learning_session_id": session_id, "client_request_id": "race"},
        actor_id=erasure.actors["teacher"], method="personal_memory")


def _race_with_erase(erasure, run, blocked, resume, *, full=False):
    other = counts(erasure.store, OTHER)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(run)
        try:
            assert blocked.wait(8), "writer did not reach the publication gate"
            erasing = pool.submit(erase, erasure, full=full)
            result = erasing.result(timeout=8)
            assert result.status_code == 200, result.text
        finally:
            resume.set()
        outcome = writer.result(timeout=8)
    assert not any(counts(erasure.store, LEARNER).values())
    assert counts(erasure.store, OTHER) == other
    return outcome


@pytest.mark.parametrize("writer,full", [("recall", False), ("recall", True), ("recall_snapshot", False),
    ("legacy_recall", False), ("prewarm", False), ("session_process", False), ("session_process", True),
    ("session_persistence", False), ("conversation_summary", False), ("lesson_summary", False),
    ("dialogue_catalog", False)])
def test_erase_fences_concurrent_memory_writer(erasure, monkeypatch, writer, full):
    store = erasure.store
    session_id = _session(erasure)
    student = erasure.actors["student"]
    runtime = FakeRuntime()
    blocked, resume = Event(), Event()
    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver", lambda settings: FakeGraphDriver([]))

    def pause():
        blocked.set()
        assert resume.wait(12), "erase did not release the writer"

    def embed(texts):
        if not blocked.is_set():
            pause()
        return FakeRuntime.embed(runtime, texts)

    if writer in ("recall", "recall_snapshot", "legacy_recall"):
        if writer == "recall_snapshot":
            read_messages = unified_memory_recall.read_own_messages

            def read_snapshot(*args, **kwargs):
                result = read_messages(*args, **kwargs)
                pause()
                return result

            monkeypatch.setattr(unified_memory_recall, "read_own_messages", read_snapshot)
        else:
            runtime.embed = embed
        recall = retrieve_conversation_context if writer == "legacy_recall" else recall_own_conversation
        run = lambda: recall(store, runtime, LEARNER, student, CHILD_TEXT)
    elif writer == "conversation_summary":
        day_payload = hierarchical_memory._day_payload

        def summarize(*args):
            pause()
            return day_payload(*args)

        monkeypatch.setattr(hierarchical_memory, "_day_payload", summarize)
        run = lambda: hierarchical_memory.build_conversation_memory(store, LEARNER, student)
    elif writer == "lesson_summary":
        session_payload = session_summaries._session_payload

        def summarize(*args):
            pause()
            return session_payload(*args)

        monkeypatch.setattr(session_summaries, "_session_payload", summarize)
        run = lambda: session_summaries.get_or_build_summaries(store, LEARNER, limit=7)
    elif writer == "dialogue_catalog":
        initial = True
        read_messages = dialogue_catalog.read_own_messages

        def read_snapshot(*args, **kwargs):
            nonlocal initial
            data = read_messages(*args, **kwargs)
            if not initial:
                pause()
            initial = False
            return data

        monkeypatch.setattr(dialogue_catalog, "read_own_messages", read_snapshot)

        def run():
            with pytest.raises(dialogue_catalog.DialogueCatalogConflict, match="erased_during_processing"):
                dialogue_catalog.rebuild_dialogue_catalog(store, runtime, LEARNER, student,
                                                            classifier=classifier_for("a" * 64))
            return {"status": "cancelled", "reason": "erased_during_processing"}
    else:
        _process_job(erasure, session_id)
        model = RecordingModelCall()
        if writer == "prewarm":
            runtime.embed = embed
            worker = MemoryWorker(store, runtime, response_journal=erasure.worker,
                unified_memory_factory=lambda *args, **kwargs: UnifiedMemoryService(store, runtime, model_call=model))
        elif writer == "session_persistence":
            def model_call(messages, purpose, schema):
                if purpose == SUMMARY_REDUCE_PROMPT:
                    pause()
                return model(messages, purpose, schema)

            worker = MemoryWorker(store, runtime, response_journal=erasure.worker,
                unified_memory_factory=lambda *args, **kwargs: UnifiedMemoryService(store, runtime, model_call=model_call))
        else:
            purposes = iter((SUMMARY_CHUNK_PROMPT, EXTRACT_PROMPT, SUMMARY_REDUCE_PROMPT))

            def chat(messages, *, response_format, **kwargs):
                purpose = next(purposes)
                if purpose == SUMMARY_REDUCE_PROMPT:
                    pause()
                return {"message": {"content": model(messages, purpose, response_format)}}

            runtime.chat = chat
            worker = MemoryWorker(store, runtime, response_journal=erasure.worker)
        run = worker.run_once
    outcome = _race_with_erase(erasure, run, blocked, resume, full=full)
    assert outcome["status"] == "cancelled"
    assert outcome["reason"] == "erased_during_processing"
    assert [row["job_id"] for row in erasure.worker.list_calls()] == [erasure.other_job]


@pytest.mark.parametrize("cached", [False, True])
def test_prewarm_does_not_publish_after_job_lease_expires(erasure, cached):
    store = erasure.store
    session_id = _session(erasure)
    _process_job(erasure, session_id)
    runtime = FakeRuntime()
    worker = MemoryWorker(store, runtime, response_journal=erasure.worker)
    job = store.claim_memory_job(worker.worker_id)

    def expire():
        with store._connect() as conn, conn.cursor() as cur:
            cur.execute("UPDATE teachcopilot.memory_jobs SET lease_until=now() WHERE id=%s", (job["job_id"],))

    if cached:
        assert prewarm_conversation_session(store, runtime, LEARNER, session_id)["status"] == "ready"
        with store._connect() as conn, conn.cursor() as cur:
            for table in ("unified_conversation_chunks", "unified_conversation_chunk_sessions"):
                cur.execute(f"DELETE FROM teachcopilot.{table} WHERE chunk_recipe=%s", (CHUNK_RECIPE,))
        expire()
    else:
        def embed(texts):
            if len(texts) == 2:
                expire()
            return FakeRuntime.embed(runtime, texts)

        runtime.embed = embed
    before = counts(store, LEARNER)
    assert worker._prewarm_session_recall(job, session_id)["status"] == "warning"
    assert counts(store, LEARNER) == before


@pytest.mark.parametrize("during_ingest", [False, True])
def test_erase_fences_graph_archive_and_purges_late_neo4j_group(erasure, monkeypatch, during_ingest):
    store = erasure.store
    archive = Archive(store.dsn)
    blocked, resume = Event(), Event()
    graph_groups = set()
    purged = []

    class Driver(FakeGraphDriver):
        def execute_query(self, query, *, group_id, **kwargs):
            super().execute_query(query, group_id=group_id, **kwargs)
            graph_groups.discard(group_id)

    monkeypatch.setattr(personal_graph_index, "_personal_graph_driver", lambda settings: Driver(purged))

    def pause():
        blocked.set()
        assert resume.wait(12), "erase did not release graph publication"

    class Graph:
        async def add_episode(self, *, group_id, **kwargs):
            assert during_ingest
            await asyncio.to_thread(pause)
            graph_groups.add(group_id)
            return SimpleNamespace(episode=SimpleNamespace(uuid="episode"), nodes=[], edges=[])

    def embed(texts):
        if not during_ingest:
            pause()
        return [[1] + [0] * 1023 for _ in texts]

    graph = Graph()
    epoch = store.get_memory_erase_epoch(LEARNER)
    lessons = [{"lesson_id": str(i), "observed_on": "2025-01-01",
                "turns": [{"turn_id": str(i), "role": "student", "text": CHILD_TEXT}]}
               for i in range(2)]

    def run():
        with pytest.raises(MemoryErasedDuringProcessing, match="erased_during_processing"):
            asyncio.run(personal_graph_index.ensure_personal_graph_index(dsn=store.dsn,
                learner_id=LEARNER, job_id="graph-job", snapshot_fingerprint="snapshot", lessons=lessons,
                runtime=SimpleNamespace(embed_many=embed), archive=archive, graph=graph,
                adapter=GraphitiAdapter(graph, archive), config_fingerprint="recipe",
                epoch_store=store, memory_epoch=epoch, purge_settings=erasure.settings))

    _race_with_erase(erasure, run, blocked, resume)
    assert not graph_groups
    assert len(purged) == (3 if during_ingest else 2)
