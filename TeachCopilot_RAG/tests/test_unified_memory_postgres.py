"""Real disposable-PostgreSQL tests for the unified memory backend (client A).

Every test runs against a fresh teachcopilot_memory_verify_* database. Models
are recording fakes: no Ollama, Gemma, Neo4j or network service is contacted.
"""
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from local_app.api import create_app
from local_app.auth import hash_password
from local_app.conversation_retrieval import ConversationEmbedder
from local_app.memory_service import MemoryWorker
from local_app.memory_store import MemoryIdempotencyConflict
from local_app.store import Store
from local_app.unified_memory import (
    UnifiedMemoryConflict,
    UnifiedMemoryService,
    UnifiedMemoryValidationError,
)
from local_app.unified_memory_processing import (
    EXTRACT_PROMPT,
    SUMMARY_CHUNK_PROMPT,
    SUMMARY_REDUCE_PROMPT,
)

LEARNER = "demo-nika-04"
OTHER_LEARNER = "demo-luna-03"
TOPIC = "math.g4.fractions.numerator_denominator"
VECTOR_DIMENSIONS = 1024


@pytest.fixture
def unified_store(tmp_path):
    """A Store on a fresh disposable loopback database with two demo learners."""
    dsn = __import__("os").getenv("TEACHCOPILOT_TEST_DSN")
    if not dsn:
        pytest.skip("set TEACHCOPILOT_TEST_DSN for isolated PostgreSQL tests")
    import os
    import shutil
    import psycopg2
    from psycopg2 import sql
    from psycopg2.extensions import make_dsn
    from scripts.verify_memory import DATABASE_PREFIX, require_local_dsn
    from pathlib import Path
    require_local_dsn(dsn)
    name = DATABASE_PREFIX + uuid4().hex[:12]
    admin = psycopg2.connect(make_dsn(dsn, dbname="postgres"))
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        store = Store(make_dsn(dsn, dbname=name))
        store.migrate()
        repo = Path(__file__).resolve().parents[2]
        shutil.copytree(repo / "learner-data/catalog", tmp_path / "learner-data/catalog",
                        dirs_exist_ok=True)
        learners = tmp_path / "learner-data/learners"
        learners.mkdir(parents=True, exist_ok=True)
        for learner in (LEARNER, OTHER_LEARNER):
            shutil.copy(repo / "learner-data/demo/learners" / f"{learner}.json", learners)
        store.import_repository(tmp_path)
        yield store
    finally:
        with admin.cursor() as cur:
            cur.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname=%s AND pid<>pg_backend_pid()", (name,))
            cur.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
        admin.close()


class Accounts:
    def __init__(self, store):
        password = "Unified memory test password 123"
        self.teacher = store.create_account("unified-teacher@synthetic.test", "Teacher",
                                            hash_password(password), "teacher")
        store.assign_learner(self.teacher["id"], LEARNER)
        store.assign_learner(self.teacher["id"], OTHER_LEARNER)
        self.student = store.create_student_account("unified-student@synthetic.test", "Student",
                                                    hash_password(password), LEARNER,
                                                    self.teacher["id"])
        self.outsider = store.create_account("unified-outsider@synthetic.test", "Outsider",
                                             hash_password(password), "teacher")
        self.password = password


@pytest.fixture
def accounts(unified_store):
    return Accounts(unified_store)


class FakeRuntime:
    """Deterministic 1024-dim embedder with immutable identity metadata."""

    def __init__(self, fail_embedding=False, chat_digest="d" * 64):
        self.settings = SimpleNamespace(chat_model="gemma4:12b", embedding_model="bge-m3",
                                        ollama_url="http://127.0.0.1:11435")
        self.fail_embedding = fail_embedding
        self.chat_digest = chat_digest
        self.embedded = []

    def model_identity(self, model_name=None):
        return "gemma4:12b@sha256:" + self.chat_digest

    def embedding_model_identity(self):
        return "bge-m3@sha256:" + "c" * 64

    def embed(self, texts):
        if self.fail_embedding:
            raise RuntimeError("embedding service is down")
        self.embedded.append(list(texts))
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text):
        casefold = text.casefold()
        vector = [0.0] * VECTOR_DIMENSIONS
        if "хомяк" in casefold:
            vector[0] = 1.0
        elif "дроб" in casefold or "числитель" in casefold:
            vector[1] = 1.0
        else:
            vector[2] = 1.0
        return vector


class RecordingModelCall:
    """Deterministic recording hook for purposes unified_*_*."""

    model_identity_static = "recording-gemma@sha256:" + "e" * 64

    def __init__(self, *, fail_chunk_ids=(), fail_extract=False):
        self.calls = []
        self.fail_chunk_ids = set(fail_chunk_ids)
        self.fail_extract = fail_extract

    def model_identity(self):
        return self.model_identity_static

    def __call__(self, messages, purpose, schema):
        self.calls.append({"purpose": purpose, "messages": messages})
        if purpose == SUMMARY_CHUNK_PROMPT:
            chunk = json.loads(messages[-1]["content"])
            if chunk.get("chunk_id") in self.fail_chunk_ids:
                raise RuntimeError("recording chunk failure")
            return json.dumps({"studied": ["дроби"], "achieved": ["ученик решил пример"],
                               "repeat": ["кратное сравнение"], "next_step": ["повторить деление"]},
                              ensure_ascii=False)
        if purpose == SUMMARY_REDUCE_PROMPT:
            return json.dumps({"studied": ["дроби и числитель"], "achieved": ["ученик решил пример"],
                               "repeat": ["кратное сравнение"], "next_step": ["решить задачу 3"]},
                              ensure_ascii=False)
        if purpose == EXTRACT_PROMPT:
            if self.fail_extract:
                raise RuntimeError("recording extraction failure")
            payload = json.loads(messages[-1]["content"])
            source_ids = payload["source_ids"]
            transcript = payload.get("transcript_chunk_untrusted") or ""
            evidence = ("У меня есть хомяк" if "У меня есть хомяк" in transcript
                        else "хомяк – мой питомец" if "хомяк – мой питомец" in transcript
                        else "хомяк")
            student_sources = {item["text"]: item["source_id"] for item in payload["chunk_sources_untrusted"]
                               if item["author_role"] == "student"}
            support = "Всё ещё путаю числитель и знаменатель."
            candidates = [{
                "category": "error_pattern",
                "proposed_value": {"error_tag": "путает числитель и знаменатель",
                                   "topic_id": TOPIC, "note": "при сравнении дробей"},
                "source_id": source_ids[0], "evidence_text": "путаю числитель и знаменатель",
                "supporting_evidence": {"source_id": student_sources[support], "evidence_text": support},
            }] if support in student_sources else []
            return json.dumps({"changes": [{
                "category": "interest", "operation": "add", "value": "хомяки",
                "scope": "durable", "explicit_durable": True,
                "source_id": source_ids[0],
                "evidence_text": evidence}],
                "candidates": candidates}, ensure_ascii=False)
        raise AssertionError(f"unexpected purpose {purpose}")


def build_service(store, accounts, *, runtime=None, model_call=None):
    return UnifiedMemoryService(store, runtime or FakeRuntime(), model_call=model_call)


def new_session(store, accounts, learner=LEARNER, actor=None, topic=TOPIC):
    session = store.create_learning_session(learner, actor or accounts.student["id"], topic,
                                            client_session_id=uuid4().hex)
    return session["id"]


def exchange(store, accounts, session_id, client_id, student_text, assistant_text):
    store.reserve_chat_message(session_id, LEARNER, client_id, student_text,
                               accounts.student["id"])
    store.complete_chat_message(session_id, client_id, assistant_text)


LESSON_TEXT = ("# План занятия\nРазбор дробей.\n## Задание 1\nСравни 1/2 и 1/3.\n"
               "## Практика\n1. Сравни 1/2 и 1/3.\n"
               "## Ответы\n1) 1/2 больше\n2) подсказка учителю\n## Ход занятия\nОбсуждение.")
VALIDATION = {"status": "passed", "issues": []}


# ----------------------------------------------------------------- lessons
def test_lesson_save_get_confirm_and_redaction_roundtrip(unified_store, accounts):
    service = build_service(unified_store, accounts)
    teacher, student = accounts.teacher, accounts.student
    saved = service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=45,
                                lesson_text=LESSON_TEXT, answers_text="Полные ответы учителю.",
                                validation=VALIDATION, request_id="lesson-req-1",
                                memory_revision="mem-rev-1")
    assert saved["status"] == "draft" and saved["revision"] == 1
    assert saved["lesson_id"] and saved["topic_id"] == TOPIC

    replayed = service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=45,
                                   lesson_text=LESSON_TEXT, answers_text="Полные ответы учителю.",
                                   validation=VALIDATION, request_id="lesson-req-1",
                                   memory_revision="mem-rev-1")
    assert replayed["lesson_id"] == saved["lesson_id"]

    with pytest.raises((UnifiedMemoryConflict, UnifiedMemoryValidationError)):
        service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=45,
                            lesson_text="Другой текст", answers_text="", validation=VALIDATION,
                            request_id="lesson-req-1", memory_revision="mem-rev-1")
    with pytest.raises(UnifiedMemoryValidationError):
        service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=45,
                            lesson_text="Без валидации", answers_text="",
                            validation={"status": "failed"}, request_id="lesson-req-2",
                            memory_revision="mem-rev-1")
    with pytest.raises(PermissionError):
        service.save_lesson(LEARNER, student["id"], topic_id=TOPIC, minutes=45,
                            lesson_text=LESSON_TEXT, answers_text="", validation=VALIDATION,
                            request_id="lesson-req-3", memory_revision="mem-rev-1")

    confirmed = service.confirm_lesson(LEARNER, teacher["id"], saved["lesson_id"],
                                       expected_revision=1, request_id="confirm-req-1")
    assert confirmed["status"] == "approved" and confirmed["confirmed"] is True
    idempotent = service.confirm_lesson(LEARNER, teacher["id"], saved["lesson_id"],
                                        expected_revision=1, request_id="confirm-req-1")
    assert idempotent["confirmed"] is False and idempotent["status"] == "approved"
    with pytest.raises(UnifiedMemoryConflict):
        service.confirm_lesson(LEARNER, teacher["id"], saved["lesson_id"],
                               expected_revision=2, request_id="confirm-req-2")
    with pytest.raises(PermissionError):
        service.confirm_lesson(LEARNER, student["id"], saved["lesson_id"],
                               expected_revision=1, request_id="confirm-req-3")

    teacher_view = service.get_lesson(LEARNER, teacher["id"], saved["lesson_id"], audience="teacher")
    assert "1) 1/2 больше" in teacher_view["lesson_text"]
    assert teacher_view["answers_text"] == "Полные ответы учителю."
    student_view = service.get_lesson(LEARNER, student["id"], saved["lesson_id"], audience="teacher")
    assert student_view["audience"] == "student" and student_view["answer_redacted"] is True
    assert "1) 1/2 больше" not in student_view["lesson_text"]
    assert student_view["answers_text"] == ""
    assert student_view["status"] == "approved"
    teacher_student_view = service.get_lesson(LEARNER, teacher["id"], saved["lesson_id"],
                                              audience="student")
    assert teacher_student_view["answer_redacted"] is True
    with pytest.raises(LookupError):
        service.get_lesson(LEARNER, teacher["id"], "00000000-0000-0000-0000-000000000000",
                           audience="teacher")
    with pytest.raises(UnifiedMemoryValidationError):
        service.get_lesson(LEARNER, teacher["id"], saved["lesson_id"], audience="admin")


def test_student_fast_memory_uses_own_session_while_recall_finds_fraction_plan(unified_store, accounts):
    service = build_service(unified_store, accounts)
    teacher, student = accounts.teacher["id"], accounts.student["id"]
    lesson = service.save_lesson(
        LEARNER, teacher, topic_id=TOPIC, minutes=30, request_id="fraction-plan",
        lesson_text="# Дроби\n## Практика\n1. Сравни дроби.\n# Ответы\n## Практика\n1. Скрытый ключ",
        answers_text="", validation=VALIDATION, memory_revision=None,
    )
    lesson_id = lesson["lesson_id"]
    service.confirm_lesson(LEARNER, teacher, lesson_id, expected_revision=1, request_id="confirm-plan")
    teacher_session = new_session(unified_store, accounts, actor=teacher)
    service.attach_lesson(LEARNER, teacher, teacher_session, lesson_id, request_id="attach-teacher")
    assert service.fast_memory(LEARNER, student)["session"] is None
    with pytest.raises(PermissionError):
        service.fast_memory(LEARNER, student, session_id=teacher_session)
    own_session = new_session(unified_store, accounts)
    service.attach_lesson(LEARNER, teacher, own_session, lesson_id, request_id="attach-student")
    service.update_lesson_state(LEARNER, teacher, teacher_session, expected_revision=1,
                                request_id="update-teacher", state={"stage": "practice"})
    assert service.fast_memory(LEARNER, student)["session"]["session_id"] == own_session
    assert service.fast_memory(LEARNER, teacher)["session"]["session_id"] == teacher_session
    result = service.recall(LEARNER, student, "Помнишь наш прошлый урок про дроби?")
    assert [doc["lesson_id"] for doc in result["context_documents"]] == [lesson_id]
    assert "Сравни дроби" in result["context_documents"][0]["text"]
    assert "Скрытый ключ" not in result["context_documents"][0]["text"]
    tasks = service.lesson_tasks(LEARNER, student, lesson_id, audience="student")
    assert [item["prompt_text"] for item in tasks["items"]] == ["Сравни дроби."]


def test_attach_lesson_state_update_and_cas_conflicts(unified_store, accounts):
    service = build_service(unified_store, accounts)
    teacher, student = accounts.teacher, accounts.student
    lesson = service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=45,
                                 lesson_text=LESSON_TEXT, answers_text="", validation=VALIDATION,
                                 request_id="attach-lesson-1", memory_revision="mem-rev-1")
    service.confirm_lesson(LEARNER, teacher["id"], lesson["lesson_id"],
                           expected_revision=1, request_id="attach-confirm-1")
    draft_attach = service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=30,
                                       lesson_text="# План\nЧерновик.", answers_text="",
                                       validation=VALIDATION, request_id="attach-lesson-2",
                                       memory_revision="mem-rev-1")
    session_id = new_session(unified_store, accounts)
    with pytest.raises(UnifiedMemoryValidationError):
        service.attach_lesson(LEARNER, teacher["id"], session_id, draft_attach["lesson_id"],
                              request_id="attach-req-0")
    state = service.attach_lesson(LEARNER, teacher["id"], session_id, lesson["lesson_id"],
                                  request_id="attach-req-1")
    assert state["stage"] == "not_started" and state["revision"] == 1
    replay = service.attach_lesson(LEARNER, teacher["id"], session_id, lesson["lesson_id"],
                                   request_id="attach-req-1")
    assert replay["revision"] == 1
    missing = service.lesson_state(LEARNER, teacher["id"], new_session(unified_store, accounts))
    assert missing["lesson_id"] is None and missing["stage"] is None
    with pytest.raises(PermissionError):
        service.attach_lesson(LEARNER, student["id"], session_id, lesson["lesson_id"],
                              request_id="attach-req-2")
    with pytest.raises(LookupError):
        service.attach_lesson(LEARNER, teacher["id"],
                              "00000000-0000-0000-0000-000000000000", lesson["lesson_id"],
                              request_id="attach-req-3")

    tasks = service.lesson_tasks(LEARNER, teacher["id"], lesson["lesson_id"], audience="teacher")
    assert tasks["catalog"]["status"] == "available" and tasks["items"]
    real_task_id = tasks["items"][0]["task_id"]
    updated = service.update_lesson_state(
        LEARNER, student["id"], session_id, expected_revision=1,
        state={"stage": "warmup", "pending_task_id": real_task_id, "completed_task_ids": []},
        request_id="state-req-1")
    assert updated["stage"] == "warmup" and updated["revision"] == 2 and updated["applied"]
    replayed = service.update_lesson_state(
        LEARNER, student["id"], session_id, expected_revision=99,
        state={"stage": "warmup", "pending_task_id": real_task_id, "completed_task_ids": []},
        request_id="state-req-1")
    assert replayed["applied"] is False and replayed["revision"] == 2
    with pytest.raises(UnifiedMemoryConflict):
        service.update_lesson_state(
            LEARNER, student["id"], session_id, expected_revision=1,
            state={"stage": "practice"}, request_id="state-req-2")
    with pytest.raises(UnifiedMemoryValidationError):
        service.update_lesson_state(
            LEARNER, student["id"], session_id, expected_revision=2,
            state={"stage": "finished"}, request_id="state-req-3")
    other_session = new_session(unified_store, accounts, actor=accounts.teacher["id"])
    with pytest.raises(PermissionError):
        service.update_lesson_state(
            LEARNER, accounts.outsider["id"], other_session, expected_revision=1,
            state={"stage": "practice"}, request_id="state-req-4")
    state_view = service.lesson_state(LEARNER, student["id"], session_id)
    assert state_view["stage"] == "warmup" and state_view["pending_task_id"] == real_task_id


def test_list_lessons_visibility_by_role(unified_store, accounts):
    service = build_service(unified_store, accounts)
    teacher, student = accounts.teacher, accounts.student
    draft = service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=45,
                                lesson_text=LESSON_TEXT, answers_text="", validation=VALIDATION,
                                request_id="list-draft-1", memory_revision="mem-rev-1")
    approved = service.save_lesson(LEARNER, teacher["id"], topic_id=TOPIC, minutes=30,
                                   lesson_text="# План\nОдобрен.", answers_text="",
                                   validation=VALIDATION, request_id="list-approved-1",
                                   memory_revision="mem-rev-1")
    service.confirm_lesson(LEARNER, teacher["id"], approved["lesson_id"],
                           expected_revision=1, request_id="list-confirm-1")
    teacher_view = service.list_lessons(LEARNER, teacher["id"])
    assert {item["status"] for item in teacher_view["lessons"]} == {"draft", "approved"}
    student_view = service.list_lessons(LEARNER, student["id"])
    assert {item["lesson_id"] for item in student_view["lessons"]} == {approved["lesson_id"]}
    for item in teacher_view["lessons"] + student_view["lessons"]:
        assert "lesson_text" not in item and "answers_text" not in item
    with pytest.raises(PermissionError):
        service.list_lessons(LEARNER, accounts.outsider["id"])


# --------------------------------------------------------------- fast memory
def test_fast_memory_projection_is_cheap_opaque_and_merge_aware(unified_store, accounts):
    service = build_service(unified_store, accounts)
    before = unified_store.get_revision(LEARNER)
    result = service.fast_memory(LEARNER, accounts.student["id"])
    assert result["method"] == "unified_fast_memory"
    assert result["learner_id"] == LEARNER
    assert isinstance(result["revision"], str) and result["revision"].startswith("um-")
    assert set(result["personal"]) == {"interests", "avoided_interests", "preferences"}
    assert set(result["learning"]) == {"goals", "confirmed_observations", "errors", "help",
                                       "unfinished"}
    profile_interests = [item["value"] for item in result["personal"]["interests"]
                         if item["origin"] == "profile"]
    assert profile_interests, "demo card must carry profile interests"
    assert result["learning"]["goals"] and result["learning"]["goals"][0]["goal"]
    assert result["session"] is None
    again = service.fast_memory(LEARNER, accounts.student["id"])
    assert again["revision"] == result["revision"]
    assert unified_store.get_revision(LEARNER) == before

    applied = unified_store.append_personal_change(
        LEARNER, category="interest", operation="add", value="хомяки", scope="durable",
        status="applied", explicit_durable=True, request_id="fast-change-1")
    assert applied["created"]
    after = service.fast_memory(LEARNER, accounts.teacher["id"])
    values = [item["value"] for item in after["personal"]["interests"]]
    assert "хомяки" in values
    assert any(item["origin"] == "conversation" and item["value"] == "хомяки"
               for item in after["personal"]["interests"])
    assert after["revision"] != result["revision"]
    # A personal change must not invalidate the academic card revision.
    assert unified_store.get_revision(LEARNER) == before

    reverted = unified_store.revert_personal_change(LEARNER, applied["id"],
                                                    accounts.teacher["id"])
    assert reverted["reverted"]
    restored = service.fast_memory(LEARNER, accounts.teacher["id"])
    assert "хомяки" not in [item["value"] for item in restored["personal"]["interests"]]

    with pytest.raises(PermissionError):
        service.fast_memory(LEARNER, accounts.outsider["id"])
    with pytest.raises(LookupError):
        service.fast_memory(LEARNER, accounts.teacher["id"], session_id="00000000-0000-0000-0000-000000000000")


# ---------------------------------------------------------- session processing
def seeded_completed_session(store, accounts, *, extra_turns=0):
    session_id = new_session(store, accounts)
    exchange(store, accounts, session_id, "msg-1",
             "У меня есть хомяк, я люблю про него задачи, но путаю числитель и знаменатель.",
             "Отлично! Сравним 1/2 и 1/3 – какой числитель больше?")
    exchange(store, accounts, session_id, "msg-2", "хз", "Давай разберём: числитель – сверху.")
    exchange(store, accounts, session_id, "msg-3", "Всё ещё путаю числитель и знаменатель.",
             "Числитель показывает, сколько долей взяли.")
    for index in range(extra_turns):
        exchange(store, accounts, session_id, f"extra-{index}",
                 f"Сообщение номер {index} про дроби и хомяка: длинное сообщение для проверки "
                 f"разбиения транскрипта на ограниченные куски при обработке сессии номер {index}.",
                 "Ответ ассистента на сообщение.")
    store.complete_learning_session(session_id, LEARNER, accounts.student["id"])
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE kind='memory_update' AND learner_id=%s",
                    (LEARNER,))
    return session_id


def _process_archive_session(store, accounts, runtime):
    session_id = seeded_completed_session(store, accounts)
    store.enqueue_memory_job(LEARNER, TOPIC, "session_process",
        {"learning_session_id": session_id, "client_request_id": "prewarm"},
        actor_id=accounts.teacher["id"], method="personal_memory")
    service = build_service(store, accounts, runtime=runtime, model_call=RecordingModelCall())
    finished = MemoryWorker(store, runtime, unified_memory_factory=lambda *args, **kwargs: service).run_once()
    assert finished["status"] == "completed", finished["error"]
    return session_id, service, finished["result"]


def test_worker_prewarms_owner_chunks_and_message_cache(unified_store, accounts):
    runtime = FakeRuntime()
    session_id, service, result = _process_archive_session(unified_store, accounts, runtime)
    assert result["recall_prewarm"] == {"status": "ready", "chunks": 1, "messages": 6}
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT actor_id,embedding IS NOT NULL AS embedded
            FROM teachcopilot.unified_conversation_chunks WHERE learner_id=%s AND session_id=%s""",
            (LEARNER, session_id))
        assert cur.fetchall() == [{"actor_id": accounts.student["id"], "embedded": True}]
    runtime.embedded.clear()
    recall = service.recall(LEARNER, accounts.student["id"], "хомяк")
    assert recall["sources"] and recall["diagnostics"]["span_rerank"]["applied"]
    assert runtime.embedded == [["хомяк"]]


def test_erase_removes_prewarmed_owner_embeddings(unified_store, accounts):
    erase = getattr(unified_store, "erase_learner_memory", None)
    if erase is None:
        pytest.skip("learner memory erase is not available on this branch")
    runtime = FakeRuntime()
    session_id, _, result = _process_archive_session(unified_store, accounts, runtime)
    assert result["recall_prewarm"]["status"] == "ready"
    span_embedder = ConversationEmbedder(unified_store, runtime, LEARNER, accounts.student["id"],
                                         document_recipe="own-message-span-v1")

    def counts():
        with unified_store._connect() as conn, conn.cursor() as cur:
            cur.execute("""SELECT
                (SELECT count(*) FROM teachcopilot.unified_conversation_chunks
                 WHERE learner_id=%s AND session_id=%s AND embedding IS NOT NULL) AS chunks,
                (SELECT count(*) FROM teachcopilot.personal_graph_source_embedding_cache
                 WHERE learner_id=%s AND model_identity_digest=%s) AS messages""",
                (LEARNER, session_id, LEARNER, span_embedder.cache_identity))
            return cur.fetchone()

    assert counts() == {"chunks": 1, "messages": 6}
    erase(LEARNER, accounts.teacher["id"], confirm_learner_id=LEARNER)
    assert counts() == {"chunks": 0, "messages": 0}


def test_worker_records_prewarm_warning_and_leaves_failed_session_unindexed(unified_store, accounts):
    runtime = FakeRuntime()

    def fail_messages(texts):
        if "хз" in texts:
            raise RuntimeError("embedding service is down")
        return FakeRuntime.embed(runtime, texts)

    runtime.embed = fail_messages
    session_id, service, result = _process_archive_session(unified_store, accounts, runtime)
    assert result["recall_prewarm"] == {"status": "warning", "error_type": "RuntimeError"}
    assert runtime.embedded, "the failure must occur after computing chunk embeddings"
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT count(*) AS total FROM teachcopilot.unified_conversation_chunks
            WHERE learner_id=%s AND session_id=%s""", (LEARNER, session_id))
        assert cur.fetchone()["total"] == 0
        cur.execute("""SELECT count(*) AS total FROM teachcopilot.unified_conversation_chunk_sessions
            WHERE learner_id=%s AND session_key=%s""", (LEARNER, session_id))
        assert cur.fetchone()["total"] == 0
        cur.execute("""SELECT count(*) AS total FROM teachcopilot.personal_graph_source_embedding_cache
            WHERE learner_id=%s""", (LEARNER,))
        assert cur.fetchone()["total"] == 0
    runtime.embed = lambda texts: FakeRuntime.embed(runtime, texts)
    recall = service.recall(LEARNER, accounts.student["id"], "хомяк")
    assert recall["sources"] and recall["diagnostics"]["span_rerank"]["applied"]


def test_worker_retries_both_stale_jobs_when_the_second_is_already_queued(unified_store, accounts):
    store = unified_store
    actor = accounts.teacher["id"]
    first, second = [store.enqueue_memory_job(LEARNER, TOPIC, "memory_update", actor_id=actor,
                                              idempotency_key=key) for key in ("first", "second")]
    store.add_memory_source(LEARNER, TOPIC, "Новая заметка учителя.", actor, approved=True)
    worker = MemoryWorker(store, FakeRuntime())

    assert worker.run_once()["id"] == first["id"]
    for job in (first, second):
        stale = store.get_memory_job(job["id"])
        assert stale["status"] == "failed" and "stale_revision" in stale["error"]

    for job in (first, second):
        retry = worker.run_once()
        assert retry is not None, f"missing retry for {job['id']}"
        assert retry["status"] == "completed", retry["error"]
        assert retry["payload"] == {"stale_retry": 1, "retry_of": job["id"]}
        assert retry["idempotency_key"] == f"stale-retry:{job['id']}"
    assert worker.run_once() is None


def test_worker_completes_committed_session_run_after_source_revision_changes(unified_store, accounts,
                                                                             monkeypatch):
    store = unified_store
    actor = accounts.teacher["id"]
    session_id = seeded_completed_session(store, accounts)
    job = store.enqueue_memory_job(
        LEARNER, TOPIC, "session_process",
        {"learning_session_id": session_id, "client_request_id": "committed-processing"},
        actor_id=actor, method="personal_memory", idempotency_key="session-process:committed")
    model = RecordingModelCall()
    runtime = FakeRuntime()
    service = build_service(store, accounts, runtime=runtime, model_call=model)
    worker = MemoryWorker(store, runtime, unified_memory_factory=lambda *args, **kwargs: service)
    finish = store.finish_memory_job

    def finish_after_revision_change(job_id, **kwargs):
        if job_id == job["id"]:
            run = store.latest_unified_run(LEARNER, session_id)
            assert run["status"] == "completed" and run["id"] == kwargs["result"]["run_id"]
            store.add_memory_source(LEARNER, TOPIC, "Заметка после обработки.", actor, approved=True)
            assert store.get_learner_source_revision(LEARNER) > job["source_revision"]
        return finish(job_id, **kwargs)

    monkeypatch.setattr(store, "finish_memory_job", finish_after_revision_change)
    finished = worker.run_once()
    client = TestClient(create_app(store=store, runtime=runtime))
    login = client.post("/auth/login", json={"email": accounts.student["email"],
                                           "password": accounts.password})
    assert login.status_code == 200, login.text
    result = client.get(f"/learners/{LEARNER}/learning-sessions/{session_id}/processing-result",
                        headers={"Authorization": "Bearer " + login.json()["access_token"]})
    assert result.status_code == 200, result.text
    assert result.json()["status"] == finished["status"] == "completed"
    assert finished["id"] == job["id"] and finished["error"] is None
    assert result.json()["run_id"] == finished["result"]["run_id"]
    assert worker.run_once() is None
    assert [call["purpose"] for call in model.calls] == [SUMMARY_CHUNK_PROMPT, EXTRACT_PROMPT,
                                                          SUMMARY_REDUCE_PROMPT]


def test_process_session_summary_coverage_and_idempotency(unified_store, accounts):
    service = build_service(unified_store, accounts, model_call=RecordingModelCall())
    session_id = seeded_completed_session(unified_store, accounts)
    result = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-1")
    assert result["status"] == "completed" and result["provisional"] is False
    assert result["source_fingerprint"] and result["model_identity"].startswith("gemma4:12b@")
    assert result["prompt_recipe"].startswith("unified_memory_v2:")
    summary = result["summary"]
    assert summary["summary_id"] and not summary["provisional"]
    for heading in ("Что изучали", "Что получилось", "Что стоит повторить", "Следующий шаг"):
        assert heading in summary["text"]
    assert result["coverage"]["chunk_ids"] and result["coverage"]["failed_chunk_ids"] == []

    replay = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-2")
    assert replay["run_id"] == result["run_id"]
    assert replay["summary"]["summary_id"] == summary["summary_id"]

    # Replaying the same request id for the exact same snapshot stays idempotent
    # even from a freshly constructed service with the same recipe.
    conflict_service = build_service(unified_store, accounts, model_call=RecordingModelCall())
    assert conflict_service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                            request_id="proc-1")["run_id"] == result["run_id"]

    # The same request id for a different session snapshot is rejected.
    other_session = seeded_completed_session(unified_store, accounts)
    with pytest.raises(UnifiedMemoryConflict):
        conflict_service.process_session(LEARNER, accounts.teacher["id"], other_session,
                                         request_id="proc-1")

    # A teacher correction of a session source changes the exact snapshot: the
    # corrected archive produces a new run, and both summary versions stay
    # retrievable.
    expected_revision = unified_store.get_revision(LEARNER)
    expected_source_revision = unified_store.get_learner_source_revision(LEARNER)
    target = next(source["source_id"] for source in
                  unified_store.unified_session_snapshot(LEARNER, session_id)["sources"]
                  if source["author_role"] == "student" and "хомяк" in source["text"])
    correction = unified_store.correct_memory_source(
        LEARNER, target, "Правка: хомяка зовут Пух.", accounts.teacher["id"],
        expected_revision=expected_revision,
        expected_source_revision=expected_source_revision,
        client_correction_id="unified-correct-1")
    assert correction["source"]["corrects_source_id"] == target
    second = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-3")
    assert second["status"] == "completed"
    assert second["run_id"] != result["run_id"]
    assert second["summary"]["summary_id"] != summary["summary_id"]
    versions = unified_store.list_unified_summary_versions(LEARNER, session_id)
    assert len(versions) >= 2
    corrected_texts = [source["text"] for source in
                       unified_store.unified_session_snapshot(LEARNER, session_id)["sources"]]
    assert any("Пух" in text for text in corrected_texts), "correction joins the processed snapshot"

    student_view = service.processing_result(LEARNER, accounts.student["id"], session_id)
    assert student_view["available"] is True and student_view["status"] == "completed"


def test_process_session_partial_coverage_on_failed_chunk(unified_store, accounts):
    from local_app.unified_memory import session_model_chunks
    from local_app.unified_memory_processing import session_model_messages
    session_id = seeded_completed_session(unified_store, accounts, extra_turns=6)
    snapshot = unified_store.unified_session_snapshot(LEARNER, session_id)
    chunks = session_model_chunks(LEARNER, session_id,
                                  session_model_messages(snapshot["sources"]))
    assert len(chunks) >= 2, "a longer session must split into several chunks"
    failing = RecordingModelCall(fail_chunk_ids={chunk["chunk_id"] for chunk in chunks[1:]})
    service = build_service(unified_store, accounts, model_call=failing)
    result = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-partial")
    assert result["status"] == "partial" and result["provisional"] is True
    assert result["coverage"]["failed_chunk_ids"] == [chunk["chunk_id"] for chunk in chunks[1:]]
    assert result["coverage"]["included_chunk_ids"] == [chunks[0]["chunk_id"]]
    assert result["summary"]["provisional"] is True
    assert result["summary"]["text"]  # built from the successful chunks only
    assert any(warning["code"] == "summary_chunk_failed" for warning in result["warnings"])
    # The exact same snapshot and recipe do not replay into a new run.
    replay = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-partial")
    assert replay["run_id"] == result["run_id"]


def test_process_session_extraction_rules_end_to_end(unified_store, accounts):
    model = RecordingModelCall()
    service = build_service(unified_store, accounts, model_call=model)
    session_id = seeded_completed_session(unified_store, accounts)
    result = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-extract")
    # "хз" question + answer stays in the original transcript, verbatim.
    snapshot = unified_store.unified_session_snapshot(LEARNER, session_id)
    texts = [source["text"] for source in snapshot["sources"]]
    assert "хз" in texts and any("числитель больше" in text for text in texts)
    assert result["personal_changes"], "explicit durable interest must auto-apply"
    applied = result["personal_changes"][0]
    assert applied["status"] == "applied" and applied["value"] == "хомяки"
    assert applied["scope"] == "durable" and applied["evidence"]
    assert applied["source_refs"][0]["source_id"] in {source["source_id"] for source in snapshot["sources"]}
    candidates = result["academic_candidates"]
    assert candidates and candidates[0]["status"] == "pending"
    assert candidates[0]["proposed_value"]["error_tag"] == "путает числитель и знаменатель"
    assert "mastery" not in json.dumps(candidates)

    projection = unified_store.project_personal_changes(LEARNER)
    assert projection["interest"] == ["хомяки"]

    # A failed extraction run for a different model identity degrades to
    # partial without deleting anything from the earlier completed run.
    failing = build_service(unified_store, accounts,
                            runtime=FakeRuntime(chat_digest="9" * 64),
                            model_call=RecordingModelCall(fail_extract=True))
    failed = failing.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-extract-fail")
    assert failed["status"] == "partial"
    assert failed["coverage"]["extraction_failed_chunk_ids"]
    assert failed["summary"]["text"]
    assert unified_store.project_personal_changes(LEARNER) == {"interest": ["хомяки"],
                                                               "avoided_interest": [],
                                                               "preference": []}


def test_extraction_context_links_repeated_errors_and_replaces_preferences(unified_store, accounts):
    teacher_id = accounts.teacher["id"]
    student_id = accounts.student["id"]
    first_error = "А 2/5 + 1/5 тогда будет 3/10?"
    second_error = "Давай ещё раз. 3/8 + 2/8 = 5/16?"
    first_preference = "Покажи сначала ответ, а потом объясни."
    new_preference = "Больше не показывай сначала ответ. Теперь я хочу сначала сам попробовать."
    title = unified_store.catalog()[TOPIC]["title_ru"]

    class ContextModelCall(RecordingModelCall):
        def __call__(self, messages, purpose, schema):
            if purpose != EXTRACT_PROMPT:
                return super().__call__(messages, purpose, schema)
            prompt = messages[0]["content"]
            payload = json.loads(messages[-1]["content"])
            assert payload["session_topic"] == {"topic_id": TOPIC, "title": title}
            assert "Russian" in prompt
            assert "supporting_evidence" in schema["properties"]["candidates"]["items"]["properties"]
            current_id = payload["source_ids"][0]
            assert payload["chunk_sources_untrusted"][0]["source_id"] == current_id
            assert payload["chunk_sources_untrusted"][0]["author_role"] == "student"
            transcript = payload["transcript_chunk_untrusted"]
            earlier = payload["earlier_student_utterances_untrusted"]
            preferences = payload["durable_facts_untrusted"]["preferences"]
            changes, candidates = [], []

            def preference(operation, value, quote):
                return {"category": "preference", "operation": operation, "value": value,
                        "scope": "durable", "explicit_durable": True, "source_id": current_id,
                        "evidence_text": quote}

            if first_preference in transcript:
                assert not earlier
                changes.append(preference("add", "сначала ответ", first_preference))
            else:
                assert any(item["value"] == "сначала ответ" for item in preferences)
                assert all("слова ассистента" not in item["text"] for item in earlier)
                assert all("чужой ответ" not in item["text"] for item in earlier)
                previous = next(item for item in earlier if item["text"] == first_error)
                if second_error in transcript:
                    candidates.append({
                        "category": "error_pattern",
                        "proposed_value": {"topic_id": TOPIC, "error_tag": "складывает знаменатели",
                                           "note": "Складывает знаменатели одинаковых дробей."},
                        "source_id": current_id, "evidence_text": second_error,
                        "supporting_evidence": {"source_id": previous["source_id"],
                                                "evidence_text": first_error},
                    })
                if new_preference in transcript:
                    changes.extend([preference("remove", "сначала ответ", new_preference),
                                    preference("add", "сначала сам попробовать", new_preference)])
            return json.dumps({"changes": changes, "candidates": candidates}, ensure_ascii=False)

    other_student = unified_store.create_student_account(
        "extraction-other@synthetic.test", "Другой ученик", hash_password(accounts.password),
        OTHER_LEARNER, teacher_id)
    other = new_session(unified_store, accounts, learner=OTHER_LEARNER, actor=other_student["id"])
    unified_store.reserve_chat_message(other, OTHER_LEARNER, "other-1", "чужой ответ", other_student["id"])
    unified_store.complete_chat_message(other, "other-1", "Чужая беседа")
    unified_store.complete_learning_session(other, OTHER_LEARNER, other_student["id"])

    service = build_service(unified_store, accounts, model_call=ContextModelCall())
    results = []
    for index, texts in enumerate(((first_preference, first_error), (second_error,), (new_preference,))):
        session_id = new_session(unified_store, accounts)
        for turn, student_text in enumerate(texts):
            exchange(unified_store, accounts, session_id, f"context-{turn}",
                     student_text, "Это слова ассистента.")
        unified_store.complete_learning_session(session_id, LEARNER, student_id)
        results.append(service.process_session(LEARNER, teacher_id, session_id,
                                               request_id=f"extract-context-{index}"))

    first, repeated, replacement = results
    assert all(result["status"] == "completed" for result in results)
    assert first["academic_candidates"] == []
    candidate, = repeated["academic_candidates"]
    assert candidate["status"] == "pending" and candidate["category"] == "error_pattern"
    assert [ref["text"] for ref in candidate["source_refs"]] == [second_error, first_error]
    assert len({ref["session_id"] for ref in candidate["source_refs"]}) == 2
    assert {(item["operation"], item["status"]) for item in replacement["personal_changes"]} == {
        ("remove", "applied"), ("add", "applied")}
    preferences = service.fast_memory(LEARNER, teacher_id)["personal"]["preferences"]
    assert "сначала ответ" not in {item["value"] for item in preferences}
    assert "сначала сам попробовать" in {item["value"] for item in preferences}


def test_active_session_processing_is_teacher_only_and_marks_provisional(unified_store, accounts):
    service = build_service(unified_store, accounts, model_call=RecordingModelCall())
    session_id = new_session(unified_store, accounts)
    exchange(unified_store, accounts, session_id, "msg-1", "Я люблю дроби.", "Хорошо!")
    with pytest.raises(PermissionError):
        service.process_session(LEARNER, accounts.student["id"], session_id,
                                request_id="active-student")
    result = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="active-teacher")
    assert result["provisional"] is True
    status = unified_store.get_learning_session(session_id, LEARNER)["status"]
    assert status == "active", "processing must not finish an active session"


def test_second_learner_isolation_in_processing_and_recall(unified_store, accounts):
    service = build_service(unified_store, accounts, model_call=RecordingModelCall())
    session_id = seeded_completed_session(unified_store, accounts)
    other_session = new_session(unified_store, accounts, learner=OTHER_LEARNER,
                                actor=accounts.teacher["id"])
    unified_store.reserve_chat_message(other_session, OTHER_LEARNER, "other-1",
                                       "У меня нет питомца, но я люблю роботов.",
                                       accounts.teacher["id"])
    unified_store.complete_chat_message(other_session, "other-1", "Понятно, про роботов.")
    unified_store.complete_learning_session(other_session, OTHER_LEARNER, accounts.teacher["id"])
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE kind='memory_update' AND learner_id=%s",
                    (OTHER_LEARNER,))
    other_result = service.process_session(OTHER_LEARNER, accounts.teacher["id"], other_session,
                                           request_id="proc-other")
    # The recording model proposes хомяки with evidence that is not literal in
    # this archive: the validator must reject it, so no change is stored.
    assert other_result["personal_changes"] == [], "other learner must not inherit чужие facts"
    assert unified_store.project_personal_changes(OTHER_LEARNER)["interest"] == []
    assert unified_store.project_personal_changes(LEARNER)["interest"] == []

    recall = service.recall(LEARNER, accounts.student["id"], "где мой хомяк?")
    assert all("нет питомца" not in json.dumps(quote, ensure_ascii=False)
               for quote in recall["sources"]), "recall stays learner-scoped"
    other_recall = service.recall(OTHER_LEARNER, accounts.teacher["id"], "хомяк")
    assert other_recall["diagnostics"]["archive_message_count"] >= 1
    assert all("У меня есть хомяк" not in quote["text"]
               for quote in other_recall["sources"]), "cross-learner text never leaks"


# ------------------------------------------------------------- change review
def test_accepted_academic_candidates_reach_lesson_generation(unified_store, accounts):
    from local_app.lesson_agent.generation import generate_lesson

    teacher_id = accounts.teacher["id"]
    service = build_service(unified_store, accounts)
    session_id = seeded_completed_session(unified_store, accounts)
    source = unified_store.unified_session_snapshot(LEARNER, session_id)["sources"][0]
    evidence_ref = {"kind": "conversation_source", "source_id": source["source_id"]}
    entries = [
        ("error_pattern", "error_tag", "складывает знаменатели"),
        ("knowledge_observation", "note", "Сравнивает равные доли."),
        ("learning_goal", "note", "Научиться сравнивать дроби."),
    ]
    candidates = [
        unified_store.insert_academic_candidate(
            LEARNER, category=category, proposed_value={"topic_id": TOPIC, key: text},
            source_refs=[evidence_ref], session_id=session_id)
        for category, key, text in entries
    ]
    card_errors = service.fast_memory(LEARNER, teacher_id)["learning"]["errors"]
    assert not any(item.get("error_tag") == entries[0][2] for item in card_errors)
    card_error = next(item for item in card_errors if item["topic_id"] == TOPIC)
    duplicate = unified_store.insert_academic_candidate(
        LEARNER, category="error_pattern",
        proposed_value={"topic_id": TOPIC, "error_tag": card_error["error_tag"].upper()},
        source_refs=[evidence_ref], session_id=session_id)
    listing = service.list_changes(LEARNER, teacher_id)
    service.review_changes(
        LEARNER, teacher_id, expected_revision=listing["revision"], request_id="accept-academic",
        actions=[{"id": item["id"], "action": "accept"} for item in [*candidates, duplicate]])

    fast = service.fast_memory(LEARNER, teacher_id)
    assert [item for item in fast["learning"]["errors"]
            if item["error_tag"].casefold() == card_error["error_tag"].casefold()] == [card_error]
    for section, key, candidate, (_, _, text) in zip(
        ("errors", "confirmed_observations", "goals"), ("error_tag", "notes", "goal"),
        candidates, entries,
    ):
        fact, = [item for item in fast["learning"][section] if item.get(key) == text]
        assert fact["topic_id"] == TOPIC
        assert fact["origin"] == "teacher_accepted_candidate"
        assert {"kind": "academic_candidate", "candidate_id": str(candidate["id"])} in fact["source_refs"]
        assert evidence_ref in fact["source_refs"]

    calls = []

    def lesson_model(messages, purpose, schema):
        calls.append(messages)
        return LESSON_TEXT

    generate_lesson(lesson_model, profile={"grade": 4, "language": "ru"}, topic_id=TOPIC,
                    topic="Дроби", minutes=20, fast_memory=fast)
    assert all(text in calls[0][1]["content"] for _, _, text in entries)


def test_list_changes_and_teacher_review_actions(unified_store, accounts):
    service = build_service(unified_store, accounts, model_call=RecordingModelCall())
    session_id = seeded_completed_session(unified_store, accounts)
    result = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="proc-review")
    listing = service.list_changes(LEARNER, accounts.teacher["id"])
    with pytest.raises(PermissionError):
        service.list_changes(LEARNER, accounts.student["id"])
    assert listing["revision"] >= 1
    kinds = {item["kind"] for item in listing["items"]}
    assert "academic_candidate" in kinds and "personal_change" in kinds
    candidate_item = next(item for item in listing["items"] if item["kind"] == "academic_candidate")
    assert candidate_item["eligible_actions"] == ["accept", "reject"]
    change_item = next(item for item in listing["items"] if item["kind"] == "personal_change"
                       and item["status"] == "applied")
    assert change_item["eligible_actions"] == ["revert"]  # applied durable personal change

    with pytest.raises(UnifiedMemoryConflict):
        service.review_changes(LEARNER, accounts.teacher["id"],
                               actions=[{"id": candidate_item["candidate_id"], "action": "accept"}],
                               expected_revision=listing["revision"] + 5, request_id="review-1")
    with pytest.raises(PermissionError):
        service.review_changes(LEARNER, accounts.student["id"],
                               actions=[{"id": candidate_item["candidate_id"], "action": "accept"}],
                               expected_revision=listing["revision"], request_id="review-0")

    review = service.review_changes(
        LEARNER, accounts.teacher["id"],
        actions=[{"id": candidate_item["candidate_id"], "action": "accept"}],
        expected_revision=listing["revision"], request_id="review-1")
    assert review["applied"] == 1 and review["revision"] == listing["revision"] + 1
    # Canonical application recorded an approved teacher memory source.
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT content,approved FROM teachcopilot.memory_sources
            WHERE learner_id=%s AND source_key LIKE %s""",
            (LEARNER, "unified-candidate:%"))
        rows = cur.fetchall()
    assert rows and rows[0]["approved"] is True
    assert "путает числитель и знаменатель" in rows[0]["content"]

    idempotent = service.review_changes(
        LEARNER, accounts.teacher["id"],
        actions=[{"id": candidate_item["candidate_id"], "action": "accept"}],
        expected_revision=review["revision"], request_id="review-2")
    assert idempotent["applied"] == 0

    # Rejecting a proposed personal change records the teacher decision.
    proposed = unified_store.append_personal_change(
        LEARNER, category="preference", operation="add", value="решает в уме", scope="durable",
        status="proposed", request_id="propose-1")
    listing = service.list_changes(LEARNER, accounts.teacher["id"])
    review = service.review_changes(
        LEARNER, accounts.teacher["id"],
        actions=[{"id": proposed["id"], "action": "reject"}],
        expected_revision=listing["revision"], request_id="review-3")
    assert review["applied"] == 1
    assert unified_store.get_personal_change(LEARNER, proposed["id"])["status"] == "rejected"
    assert "решает в уме" not in unified_store.project_personal_changes(LEARNER)["preference"]


def test_review_revert_of_applied_personal_change(unified_store, accounts):
    service = build_service(unified_store, accounts)
    applied = unified_store.append_personal_change(
        LEARNER, category="interest", operation="add", value="динозавры", scope="durable",
        status="applied", explicit_durable=True, request_id="revert-case-1")
    assert unified_store.project_personal_changes(LEARNER)["interest"] == ["динозавры"]
    listing = service.list_changes(LEARNER, accounts.teacher["id"])
    review = service.review_changes(
        LEARNER, accounts.teacher["id"],
        actions=[{"id": applied["id"], "action": "revert"}],
        expected_revision=listing["revision"], request_id="revert-req-1")
    assert review["applied"] == 1
    assert unified_store.project_personal_changes(LEARNER)["interest"] == []
    events = unified_store.list_personal_changes(LEARNER)
    assert any(event["status"] == "reverted" and event["reverts_id"] == applied["id"]
               for event in events), "append-only history keeps the original event"
    # A second revert of the same change is a no-op, not an error.
    second = service.review_changes(
        LEARNER, accounts.teacher["id"],
        actions=[{"id": applied["id"], "action": "revert"}],
        expected_revision=review["revision"], request_id="revert-req-2")
    assert second["applied"] == 0
    assert sum(1 for event in unified_store.list_personal_changes(LEARNER)
               if event["status"] == "reverted" and event["reverts_id"] == applied["id"]) == 1


def test_reverting_processed_personal_change_preserves_evidence_and_source_refs(unified_store, accounts):
    service = build_service(unified_store, accounts, model_call=RecordingModelCall())
    session_id = seeded_completed_session(unified_store, accounts)
    service.process_session(LEARNER, accounts.teacher["id"], session_id, request_id="process-before-revert")
    applied = next(change for change in unified_store.list_personal_changes(LEARNER)
                   if change["status"] == "applied")
    assert applied["evidence"] and applied["source_refs"]

    outcome = unified_store.revert_personal_change(LEARNER, applied["id"], accounts.teacher["id"])

    assert outcome["reverted"]
    reverted = unified_store.get_personal_change(LEARNER, outcome["revert_id"])
    assert reverted["evidence"] == applied["evidence"]
    assert reverted["source_refs"] == applied["source_refs"]


# --------------------------------------------------------------------- recall
def test_recall_packs_approved_teacher_correction_with_student_quote(unified_store, accounts):
    session_id = new_session(unified_store, accounts)
    original_text = "Решил 7 примеров из 10 без ошибок."
    assistant_text = "Ты решил 7 примеров из 10 без ошибок."
    correction_text = "Дома без ошибок решено 5 примеров из 10."
    exchange(unified_store, accounts, session_id, "count", original_text, assistant_text)
    unified_store.complete_learning_session(session_id, LEARNER, accounts.student["id"])
    target = next(row["source_id"] for row in
                  unified_store.get_own_conversation_messages(LEARNER, accounts.student["id"])
                  if row["text"] == original_text)
    correction = unified_store.correct_memory_source(
        LEARNER, target, correction_text, accounts.teacher["id"],
        expected_revision=unified_store.get_revision(LEARNER),
        expected_source_revision=unified_store.get_learner_source_revision(LEARNER),
        client_correction_id="count-correction")
    service = build_service(unified_store, accounts)
    question = "Сколько примеров из 10 я решил без ошибок?"
    result = service.recall(LEARNER, accounts.student["id"], question)
    messages = json.loads(result["system_text"])["messages"]
    original = next(row for row in messages if row["text"] == original_text)
    assert original["corrected"] is True
    assert original["correction"] == {"author_role": "teacher", "text": correction_text}
    assert next(row for row in messages if row["text"] == assistant_text)["usage"] == "context_only"
    assert next(row for row in result["sources"] if row["source_id"] == target)["superseded_by"] == correction["source"]["id"]
    assert len(result["system_text"].encode("utf-8")) <= 4000

    teacher_recall = service.recall(LEARNER, accounts.teacher["id"], question)
    assert original_text not in teacher_recall["system_text"]
    assert correction_text not in teacher_recall["system_text"]


def test_recall_persisted_rrf_and_scope(unified_store, accounts):
    runtime = FakeRuntime()
    service = build_service(unified_store, accounts, runtime=runtime)
    session_id = seeded_completed_session(unified_store, accounts)
    recall = service.recall(LEARNER, accounts.student["id"], "про какого хомяка я говорил?",
                            budget_bytes=6000)
    assert recall["method"] == "conversation_retrieval"
    assert recall["text"] == recall["system_text"]
    assert recall["diagnostics"]["rrf_k"] == 60
    assert recall["diagnostics"]["search"] == "persisted_postgres_rrf"
    assert recall["evidence_ids"] == recall["source_ids"]
    assert recall["source_ids"], "the хомяк message must be found"
    assert any("хомяк" in quote["text"] for quote in recall["sources"])
    assert all(quote["role"] in ("user", "assistant") for quote in recall["sources"])
    assert any(quote.get("learning_session_id") for quote in recall["sources"])
    assert all(quote.get("activity_day") for quote in recall["sources"] if quote["role"] == "user")
    # Persisted representations: no re-embedding of already stored chunks.
    embedded_after_first = sum(len(batch) for batch in runtime.embedded)
    second = service.recall(LEARNER, accounts.student["id"], "хомяк и числитель")
    embedded_after_second = sum(len(batch) for batch in runtime.embedded)
    assert second["source_ids"]
    assert embedded_after_second - embedded_after_first <= 2, "only the query may embed again"

    empty = service.recall(LEARNER, accounts.student["id"], "квантовая физика панциря")
    assert empty["text"] == "" and empty["sources"] == [] and empty["evidence_ids"] == []

    with pytest.raises(PermissionError):
        service.recall(LEARNER, accounts.outsider["id"], "хомяк")
    with pytest.raises(LookupError):
        service.recall(LEARNER, accounts.student["id"], "хомяк",
                       session_id="00000000-0000-0000-0000-000000000000")


def test_recall_degrades_to_lexical_with_visible_diagnostic(unified_store, accounts):
    service = build_service(unified_store, accounts, runtime=FakeRuntime(fail_embedding=True))
    session_id = seeded_completed_session(unified_store, accounts)
    recall = service.recall(LEARNER, accounts.student["id"], "хомяк")
    assert recall["diagnostics"]["degraded"] is True
    assert recall["diagnostics"]["degraded_reason"] == "embedding_unavailable"
    assert recall["source_ids"], "bounded lexical fallback must still find the хомяк turn"
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT count(*) AS total FROM teachcopilot.unified_conversation_chunks
            WHERE learner_id=%s AND actor_id=%s""", (LEARNER, str(accounts.student["id"])))
        assert cur.fetchone()["total"] >= 1


def test_recall_honors_explicit_time_filter(unified_store, accounts):
    service = build_service(unified_store, accounts)
    session_id = seeded_completed_session(unified_store, accounts)
    recall = service.recall(LEARNER, accounts.student["id"], "хомяк",
                            time_filter={"from": "2020-01-01", "through": "2020-01-02"})
    assert recall["text"] == "" and recall["sources"] == []
    assert recall["diagnostics"]["matched_chunk_count"] == 0


def test_queue_constraints_accept_new_job_kinds(unified_store, accounts):
    job = unified_store.enqueue_memory_job(
        LEARNER, TOPIC, "lesson_generate",
        {"topic_id": TOPIC, "minutes": 45, "client_request_id": "gen-1"},
        actor_id=accounts.teacher["id"], idempotency_key="lesson-gen:gen-1")
    assert job["kind"] == "lesson_generate"
    session_id = new_session(unified_store, accounts)
    job = unified_store.enqueue_memory_job(
        LEARNER, TOPIC, "session_process",
        {"learning_session_id": str(session_id), "client_request_id": "sp-1"},
        actor_id=accounts.teacher["id"], method="personal_memory",
        idempotency_key="session-process:sp-1")
    assert job["kind"] == "session_process" and job["method"] == "personal_memory"
    with pytest.raises(MemoryIdempotencyConflict):
        unified_store.enqueue_memory_job(
            LEARNER, TOPIC, "lesson_generate",
            {"topic_id": TOPIC, "minutes": 30, "client_request_id": "gen-1"},
            actor_id=accounts.teacher["id"], idempotency_key="lesson-gen:gen-1")
    with pytest.raises(ValueError):
        unified_store.enqueue_memory_job(
            LEARNER, TOPIC, "lesson_generate", {"topic_id": TOPIC},
            actor_id=accounts.teacher["id"], idempotency_key="lesson-gen:bad-payload")
    with pytest.raises(ValueError):
        unified_store.enqueue_memory_job(
            LEARNER, TOPIC, "memory_update", {}, actor_id=accounts.teacher["id"],
            method="personal_memory", idempotency_key="old-kind-personal-memory")


def test_process_session_validates_candidate_topic_and_author_and_rewrites_unambiguous(unified_store, accounts):
    class MixedCandidateModelCall(RecordingModelCall):
        def __call__(self, messages, purpose, schema):
            if purpose != EXTRACT_PROMPT:
                return super().__call__(messages, purpose, schema)
            payload = json.loads(messages[-1]["content"])
            source_ids = payload["source_ids"]
            transcript = payload.get("transcript_chunk_untrusted") or ""
            if "Правка учителя" in transcript:
                return json.dumps({"changes": [], "candidates": [{
                    "category": "knowledge_observation",
                    "proposed_value": {"topic_id": TOPIC, "note": "из правки учителя"},
                    "source_id": source_ids[0], "evidence_text": "Пух",
                }]}, ensure_ascii=False)
            student_src = source_ids[0]
            assist_src = source_ids[1]
            candidates = [
                # Assistant utterance must be dropped with candidate_evidence_not_learner.
                {"category": "learning_goal",
                 "proposed_value": {"topic_id": TOPIC, "note": "from assistant"},
                 "source_id": assist_src, "evidence_text": "числитель"},
                # Invented topic must be dropped with candidate_topic_invalid.
                {"category": "learning_goal",
                 "proposed_value": {"topic_id": "fractions_addition", "note": "invented topic"},
                 "source_id": student_src, "evidence_text": "хомяк"},
                # Conflicting catalog topic must be dropped with candidate_topic_invalid.
                {"category": "knowledge_observation",
                 "proposed_value": {"topic_id": "math.g3.numbers", "note": "other catalog topic"},
                 "source_id": student_src, "evidence_text": "хомяк"},
                # Empty/missing topic rewrites unambiguously to the session topic.
                {"category": "knowledge_observation",
                 "proposed_value": {"note": "путает числитель"},
                 "source_id": student_src, "evidence_text": "У меня есть хомяк"},
            ]
            return json.dumps({"changes": [], "candidates": candidates}, ensure_ascii=False)

    session_id = new_session(unified_store, accounts, topic=TOPIC)
    exchange(unified_store, accounts, session_id, "b3-msg-1",
             "У меня есть хомяк, я путаю числитель и знаменатель.",
             "Отлично! Числитель сверху.")
    unified_store.complete_learning_session(session_id, LEARNER, accounts.student["id"])
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE kind='memory_update' AND learner_id=%s",
                    (LEARNER,))
    target = next(source["source_id"] for source in
                  unified_store.unified_session_snapshot(LEARNER, session_id)["sources"]
                  if source["author_role"] == "student")
    unified_store.correct_memory_source(
        LEARNER, target, "Правка учителя: хомяка зовут Пух, тему усвоил.", accounts.teacher["id"],
        expected_revision=unified_store.get_revision(LEARNER),
        expected_source_revision=unified_store.get_learner_source_revision(LEARNER),
        client_correction_id="b3-corr-1")

    service = build_service(unified_store, accounts, model_call=MixedCandidateModelCall())
    result = service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                     request_id="b3-proc-1")
    warning_codes = [w["code"] for w in result["warnings"]]
    assert "candidate_evidence_not_learner" in warning_codes
    assert warning_codes.count("candidate_topic_invalid") == 2
    assert len(result["academic_candidates"]) == 2
    assert all(c["proposed_value"]["topic_id"] == TOPIC for c in result["academic_candidates"])
    assert all(c["source_refs"][0]["author_role"] != "assistant"
               for c in result["academic_candidates"])
    assert "fractions_addition" not in json.dumps(result["academic_candidates"], ensure_ascii=False)

    # A session without a specific topic ("general") accepts known catalog topics
    # and drops invented topics.
    class GeneralTopicModelCall(RecordingModelCall):
        def __call__(self, messages, purpose, schema):
            if purpose != EXTRACT_PROMPT:
                return super().__call__(messages, purpose, schema)
            student_src = json.loads(messages[-1]["content"])["source_ids"][0]
            return json.dumps({"changes": [], "candidates": [
                {"category": "knowledge_observation",
                 "proposed_value": {"topic_id": TOPIC, "note": "знает дроби"},
                 "source_id": student_src, "evidence_text": "решал дроби"},
                {"category": "learning_goal",
                 "proposed_value": {"topic_id": "fractions_addition", "note": "выдумка"},
                 "source_id": student_src, "evidence_text": "решал дроби"},
            ]}, ensure_ascii=False)

    general_session = new_session(unified_store, accounts, topic="general")
    exchange(unified_store, accounts, general_session, "b3-gen-1",
             "Я вчера решал дроби и задачи.", "Отлично!")
    unified_store.complete_learning_session(general_session, LEARNER, accounts.student["id"])
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE kind='memory_update' AND learner_id=%s",
                    (LEARNER,))
    gen_service = build_service(unified_store, accounts, model_call=GeneralTopicModelCall())
    gen_result = gen_service.process_session(LEARNER, accounts.teacher["id"], general_session,
                                             request_id="b3-gen-proc")
    assert any(w["code"] == "candidate_topic_invalid" for w in gen_result["warnings"])
    assert len(gen_result["academic_candidates"]) == 1
    assert gen_result["academic_candidates"][0]["proposed_value"]["topic_id"] == TOPIC


def test_processing_result_student_projection_omits_candidates_and_personal_evidence(unified_store, accounts):
    class ProjectionModelCall(RecordingModelCall):
        def __call__(self, messages, purpose, schema):
            if purpose != EXTRACT_PROMPT:
                return super().__call__(messages, purpose, schema)
            student_src = json.loads(messages[-1]["content"])["source_ids"][0]
            return json.dumps({
                "changes": [{
                    "category": "preference", "operation": "add", "value": "примеры с животными",
                    "scope": "durable", "explicit_durable": False,
                    "source_id": student_src, "evidence_text": "хомяк"},
                ],
                "candidates": [{
                    "category": "knowledge_observation",
                    "proposed_value": {"topic_id": TOPIC, "note": "Путает числитель и знаменатель."},
                    "source_id": student_src, "evidence_text": "числитель"},
                ],
            }, ensure_ascii=False)

    session_id = new_session(unified_store, accounts, topic=TOPIC)
    exchange(unified_store, accounts, session_id, "b3-proj-1",
             "У меня есть хомяк, я путаю числитель и знаменатель.",
             "Давай разберём числитель.")
    unified_store.complete_learning_session(session_id, LEARNER, accounts.student["id"])
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE kind='memory_update' AND learner_id=%s",
                    (LEARNER,))
    service = build_service(unified_store, accounts, model_call=ProjectionModelCall())
    service.process_session(LEARNER, accounts.teacher["id"], session_id, request_id="b3-proj-run")

    teacher_view = service.processing_result(LEARNER, accounts.teacher["id"], session_id)
    assert teacher_view["available"] is True and teacher_view["summary"]["text"]
    assert teacher_view["academic_candidates"]
    assert teacher_view["personal_changes"] and teacher_view["personal_changes"][0]["evidence"]

    student_view = service.processing_result(LEARNER, accounts.student["id"], session_id)
    assert student_view["available"] is True and student_view["status"] == "completed"
    assert student_view["summary"]["text"] == teacher_view["summary"]["text"]
    assert "academic_candidates" not in student_view
    assert "personal_changes" not in student_view

    teacher_only_session = new_session(unified_store, accounts, actor=accounts.teacher["id"])
    with pytest.raises(PermissionError):
        service.processing_result(LEARNER, accounts.student["id"], teacher_only_session)
