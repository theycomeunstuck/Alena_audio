"""Memory API for an external tutor that generates answers itself (TC1).

Real disposable PostgreSQL; models are recording fakes.
"""
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from local_app.api import create_app
from local_app.auth import hash_password
from local_app.autonomous_division import TOPIC as AUTONOMOUS_TOPIC
from local_app.config import Settings
from local_app.memory_store import MemoryIdempotencyConflict
from local_app.rag import RagService
from tests.test_learner_history_export import _headers
from tests.test_memory_api_flow import InspectableRag
from tests.test_memory_switch_derived_postgres import derived_counts
from tests.test_unified_memory_postgres import (
    LEARNER,
    LESSON_TEXT,
    OTHER_LEARNER,
    TOPIC,
    VALIDATION,
    FakeRuntime,
    RecordingModelCall,
    accounts,  # noqa: F401
    build_service,
    new_session,
    unified_store,  # noqa: F401
)

STUDENT_TEXT = "У меня есть хомяк, и я путаю числитель и знаменатель."
TUTOR_TEXT = "Внешний репетитор: давай разрежем пиццу на четыре части."
NOTE_MARKER = "ЗАМЕТКА-УЧИТЕЛЯ-НЕ-ДЛЯ-УЧЕНИКА"


def _client(store, *, enabled=True, rag=None):
    settings = Settings(database_url=store.dsn, context_tokens=16384, personal_memory_enabled=enabled)
    runtime = FakeRuntime()
    runtime.settings = settings
    return TestClient(create_app(settings=settings, store=store, runtime=runtime,
                                 rag_service=rag or InspectableRag()))


def _exchange_url(session_id, learner=LEARNER):
    return f"/learners/{learner}/learning-sessions/{session_id}/exchanges"


def _body(client_id="ext-1", student=STUDENT_TEXT, assistant=TUTOR_TEXT):
    return {"client_message_id": client_id, "student_text": student, "assistant_text": assistant}


CONTEXT_URL = f"/learners/{LEARNER}/memory/context"


def _turns(store, session_id):
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT client_message_id,status,source_id,assistant_source_id
            FROM teachcopilot.learning_messages WHERE learning_session_id=%s
            ORDER BY client_message_id""", (session_id,))
        return [dict(row) for row in cur.fetchall()]


def _sources(store, session_id):
    return [(row["author_role"], row["content"]) for row in store.list_learning_messages(session_id)]


def test_exchange_is_stored_like_a_chat_turn_and_found_by_both_recalls(unified_store, accounts):  # noqa: F811
    store, rag = unified_store, InspectableRag()
    client = _client(store, rag=rag)
    student = _headers(client, accounts.student, accounts.password)
    teacher = _headers(client, accounts.teacher, accounts.password)
    session_id = new_session(store, accounts)

    created = client.post(_exchange_url(session_id), headers=student, json=_body())
    assert created.status_code == 201, created.text
    stored = created.json()
    assert set(stored) == {"student_source_id", "assistant_source_id", "replayed"}
    assert stored["replayed"] is False
    assert _sources(store, session_id) == [("student", STUDENT_TEXT), ("assistant", TUTOR_TEXT)]
    assert _turns(store, session_id) == [{
        "client_message_id": "ext-1", "status": "completed",
        "source_id": stored["student_source_id"],
        "assistant_source_id": stored["assistant_source_id"]}]
    # The same derived refresh as after a chat turn.
    assert derived_counts(store)["conversation_summary_versions"] > 0

    replay = client.post(_exchange_url(session_id), headers=student, json=_body())
    assert replay.status_code == 200, replay.text
    assert replay.json() == {**stored, "replayed": True}
    for changed in (_body(student="Другой текст ученика."), _body(assistant="Другой ответ."),
                    _body(assistant="")):
        conflict = client.post(_exchange_url(session_id), headers=student, json=changed)
        assert conflict.status_code == 409, conflict.text
    assert len(_sources(store, session_id)) == 2

    # An ordinary chat turn in the same session sees the external one as dialogue history,
    # and the chat route accepts neither a changed text under the used id nor a second call.
    chat = {"learning_session_id": session_id, "client_message_id": "chat-1",
            "messages": [{"role": "user", "content": "Что дальше?"}]}
    assert client.post("/v1/chat/completions", headers=student, json=chat).status_code == 200
    history = [message["content"] for message in rag.calls[-1][0]]
    assert history[:2] == [STUDENT_TEXT, TUTOR_TEXT]
    replayed_chat = client.post("/v1/chat/completions", headers=student, json={
        "learning_session_id": session_id, "client_message_id": "ext-1",
        "messages": [{"role": "user", "content": STUDENT_TEXT}]})
    assert replayed_chat.status_code == 200, replayed_chat.text
    assert replayed_chat.json()["choices"][0]["message"]["content"] == TUTOR_TEXT
    assert len(rag.calls) == 1

    context = client.get(CONTEXT_URL, headers=student, params={"q": "хомяк"})
    assert context.status_code == 200, context.text
    data = context.json()
    assert set(data) == {"fast_memory", "fast_memory_text", "recall", "budget"}
    assert data["budget"] == {"requested": None, "applied": 12000}
    recall = data["recall"]
    assert set(recall) == {"system_text", "source_ids", "context_documents", "diagnostics"}
    assert set(recall["diagnostics"]) == {"budget", "matched_chunk_count"}
    assert recall["diagnostics"]["budget"] == 12000
    assert recall["diagnostics"]["matched_chunk_count"] >= 1
    assert stored["student_source_id"] in recall["source_ids"]
    assert "путаю числитель и знаменатель" in recall["system_text"]
    assert "разрежем пиццу" in recall["system_text"]

    preview = client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher, params={"q": "хомяк"})
    assert preview.status_code == 200, preview.text
    assert stored["student_source_id"] in preview.json()["source_ids"]
    assert preview.json()["text"] == recall["system_text"]

    small = client.get(CONTEXT_URL, headers=student, params={"q": "хомяк", "budget": 900}).json()
    assert small["budget"] == {"requested": 900, "applied": 900}
    assert small["recall"]["diagnostics"]["budget"] == 900
    assert len(small["recall"]["system_text"].encode("utf-8")) <= 900
    large = client.get(CONTEXT_URL, headers=student, params={"budget": 10**9}).json()
    assert large["budget"] == {"requested": 10**9, "applied": 12000}
    assert large["recall"] is None
    assert client.get(CONTEXT_URL, headers=student, params={"q": "   "}).status_code == 422
    assert client.get(CONTEXT_URL, headers=student, params={"budget": 0}).status_code == 422


def test_exchange_without_reply_keeps_the_student_message(unified_store, accounts):  # noqa: F811
    store = unified_store
    client = _client(store)
    student = _headers(client, accounts.student, accounts.password)
    session_id = new_session(store, accounts)

    created = client.post(_exchange_url(session_id), headers=student, json=_body(assistant=""))
    assert created.status_code == 201, created.text
    stored = created.json()
    assert stored["assistant_source_id"] is None
    assert _sources(store, session_id) == [("student", STUDENT_TEXT)]
    assert _turns(store, session_id)[0]["status"] == "completed"
    replay = client.post(_exchange_url(session_id), headers=student, json=_body(assistant=""))
    assert replay.status_code == 200 and replay.json() == {**stored, "replayed": True}
    assert client.post(_exchange_url(session_id), headers=student, json=_body()).status_code == 409

    # The turn does not block the session and is a source of recall and summaries.
    assert client.post(_exchange_url(session_id), headers=student,
                       json=_body("ext-2", "Ещё вопрос про дроби.")).status_code == 201
    found = client.get(CONTEXT_URL, headers=student, params={"q": "хомяк"}).json()["recall"]
    assert stored["student_source_id"] in found["source_ids"]
    completed = client.post(f"/learning-sessions/{session_id}/complete", headers=student)
    assert completed.status_code == 202, completed.text
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT payload::text AS payload FROM teachcopilot.session_summary_versions
            WHERE learning_session_id=%s""", (session_id,))
        assert any("хомяк" in row["payload"] for row in cur.fetchall())


def test_exchange_access_session_state_and_validation(unified_store, accounts):  # noqa: F811
    store = unified_store
    teacher_id = accounts.teacher["id"]
    second = store.create_student_account("second-tc1@synthetic.test", "Second",
                                          hash_password(accounts.password), LEARNER, teacher_id)
    foreign = store.create_student_account("foreign-tc1@synthetic.test", "Foreign",
                                           hash_password(accounts.password), OTHER_LEARNER, teacher_id)
    admin = store.create_account("admin-tc1@synthetic.test", "Admin",
                                 hash_password(accounts.password), "admin")
    client = _client(store)
    headers = {name: _headers(client, account, accounts.password) for name, account in (
        ("student", accounts.student), ("teacher", accounts.teacher), ("outsider", accounts.outsider),
        ("second", second), ("foreign", foreign), ("admin", admin))}
    session_id = new_session(store, accounts)
    teacher_session = new_session(store, accounts, actor=teacher_id)

    assert client.post(_exchange_url(session_id), json=_body()).status_code == 401
    for name in ("teacher", "outsider", "admin", "second", "foreign"):
        denied = client.post(_exchange_url(session_id), headers=headers[name], json=_body())
        assert denied.status_code == 403, (name, denied.text)
    # A teacher cannot write even into a session that teacher opened.
    assert client.post(_exchange_url(teacher_session), headers=headers["teacher"],
                       json=_body()).status_code == 403
    assert client.post(_exchange_url(teacher_session), headers=headers["student"],
                       json=_body()).status_code == 403
    for missing in ("00000000-0000-0000-0000-000000000000", "not-a-uuid"):
        assert client.post(_exchange_url(missing), headers=headers["student"],
                           json=_body()).status_code == 404
    for bad in (_body(client_id=""), _body(client_id="x" * 181), _body(student=""),
                _body(student="   "), _body(student="x" * 4001), _body(assistant="x" * 8001),
                {**_body(), "author_role": "teacher"},
                {"client_message_id": "ext-1", "student_text": STUDENT_TEXT}):
        rejected = client.post(_exchange_url(session_id), headers=headers["student"], json=bad)
        assert rejected.status_code == 422, rejected.text
    assert _sources(store, session_id) == [] and _sources(store, teacher_session) == []
    assert client.post(_exchange_url(session_id), headers=headers["student"],
                       json=_body("x" * 180, "я" * 4000, "я" * 8000)).status_code == 201

    # A chat turn that is still being generated blocks the session.
    store.reserve_chat_message(session_id, LEARNER, "pending-1", "Жду ответ.", accounts.student["id"])
    for body in (_body("ext-2"), _body("pending-1", "Жду ответ.")):
        busy = client.post(_exchange_url(session_id), headers=headers["student"], json=body)
        assert busy.status_code == 409, busy.text
    assert _turns(store, session_id)[0]["status"] == "pending"
    # A failed chat turn is not silently completed by the exchange route.
    store.fail_chat_message(session_id, "pending-1", unknown_outcome=False)
    assert client.post(_exchange_url(session_id), headers=headers["student"],
                       json=_body("pending-1", "Жду ответ.")).status_code == 409

    assert client.post(f"/learning-sessions/{session_id}/complete",
                       headers=headers["student"]).status_code == 202
    for body in (_body("ext-3"), _body("x" * 180, "я" * 4000, "я" * 8000)):
        closed = client.post(_exchange_url(session_id), headers=headers["student"], json=body)
        assert closed.status_code == 409, closed.text

    autonomous = store.create_learning_session(LEARNER, accounts.student["id"], AUTONOMOUS_TOPIC,
                                               mode="autonomous_division")
    refused = client.post(_exchange_url(autonomous["id"]), headers=headers["student"], json=_body())
    assert refused.status_code == 409, refused.text
    assert _sources(store, autonomous["id"]) == []

    for name in ("teacher", "outsider", "admin", "foreign"):
        denied = client.get(CONTEXT_URL, headers=headers[name], params={"q": "хомяк"})
        assert denied.status_code == 403, (name, denied.text)
    assert client.get(CONTEXT_URL).status_code == 401
    # Another account of the same learner: not the owner of this session, and its own archive only.
    assert client.get(CONTEXT_URL, headers=headers["second"],
                      params={"learning_session_id": session_id}).status_code == 403
    own = client.get(CONTEXT_URL, headers=headers["second"], params={"q": "дроби"})
    assert own.status_code == 200, own.text
    assert own.json()["recall"]["source_ids"] == []
    assert "яяяя" not in own.json()["recall"]["system_text"]
    assert client.get(CONTEXT_URL, headers=headers["student"],
                      params={"learning_session_id": "not-a-uuid"}).status_code == 404


def test_context_is_the_student_projection_without_teacher_notes_or_answers(unified_store, accounts):  # noqa: F811
    store = unified_store
    teacher_id = accounts.teacher["id"]
    card = store.get_card(LEARNER)
    card["knowledge"] = [{"topic_id": TOPIC, "status": "learning", "notes": NOTE_MARKER}]
    card["tutor_notes"] = NOTE_MARKER
    from psycopg2.extras import Json
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("UPDATE teachcopilot.learners SET card=%s WHERE learner_id=%s", (Json(card), LEARNER))
    service = build_service(store, accounts)
    lesson = service.save_lesson(LEARNER, teacher_id, topic_id=TOPIC, minutes=20,
                                 lesson_text=LESSON_TEXT, answers_text="КЛЮЧ-УЧИТЕЛЯ",
                                 validation=VALIDATION, request_id="tc1-lesson", memory_revision=None)
    service.confirm_lesson(LEARNER, teacher_id, lesson["lesson_id"],
                           expected_revision=1, request_id="tc1-confirm")
    session_id = new_session(store, accounts)
    service.attach_lesson(LEARNER, teacher_id, session_id, lesson["lesson_id"], request_id="tc1-attach")

    client = _client(store)
    student = _headers(client, accounts.student, accounts.password)
    teacher = _headers(client, accounts.teacher, accounts.password)
    fast_full = client.get(f"/learners/{LEARNER}/fast-memory", headers=teacher)
    assert NOTE_MARKER in fast_full.text

    params = {"learning_session_id": session_id, "q": "дроби"}
    response = client.get(CONTEXT_URL, headers=student, params=params)
    assert response.status_code == 200, response.text
    data = response.json()
    fast = client.get(f"/learners/{LEARNER}/fast-memory", headers=student,
                      params={"learning_session_id": session_id})
    assert data["fast_memory"] == fast.json()
    assert data["fast_memory"]["session"]["session_id"] == session_id
    assert data["fast_memory_text"] == RagService._fast_memory_block(data["fast_memory"])
    assert "<unified_fast_memory_untrusted>" in data["fast_memory_text"]
    documents = data["recall"]["context_documents"]
    assert [doc["lesson_id"] for doc in documents] == [lesson["lesson_id"]]
    assert "Сравни 1/2 и 1/3" in documents[0]["text"]
    for secret in (NOTE_MARKER, "1/2 больше", "подсказка учителю", "КЛЮЧ-УЧИТЕЛЯ"):
        assert secret not in response.text, secret


def test_switch_off_still_archives_exchanges_but_serves_no_context(unified_store, accounts):  # noqa: F811
    store = unified_store
    client = _client(store, enabled=False)
    student = _headers(client, accounts.student, accounts.password)
    teacher = _headers(client, accounts.teacher, accounts.password)
    session_id = new_session(store, accounts)

    created = client.post(_exchange_url(session_id), headers=student, json=_body())
    assert created.status_code == 201, created.text
    assert _sources(store, session_id) == [("student", STUDENT_TEXT), ("assistant", TUTOR_TEXT)]
    assert not any(derived_counts(store).values()), derived_counts(store)
    for params in ({}, {"q": "хомяк"}, {"learning_session_id": session_id}):
        off = client.get(CONTEXT_URL, headers=student, params=params)
        assert off.status_code == 503, off.text
        assert off.json()["detail"] == "personal memory is disabled"
    assert client.get(CONTEXT_URL, headers=teacher).status_code == 403


def test_exchange_is_processed_exported_and_erased(unified_store, accounts):  # noqa: F811
    store = unified_store
    teacher_id = accounts.teacher["id"]
    client = _client(store)
    student = _headers(client, accounts.student, accounts.password)
    teacher = _headers(client, accounts.teacher, accounts.password)
    session_id = new_session(store, accounts)
    first = client.post(_exchange_url(session_id), headers=student,
                        json=_body(student="У меня есть хомяк, я люблю про него задачи.")).json()
    assert client.post(f"/learning-sessions/{session_id}/complete", headers=student).status_code == 202

    model = RecordingModelCall()
    service = build_service(store, accounts, model_call=model)
    processed = service.process_session(LEARNER, teacher_id, session_id, request_id="tc1-process")
    assert [change["value"] for change in processed["personal_changes"]] == ["хомяки"]
    assert any("разрежем пиццу" in message["content"] for call in model.calls for message in call["messages"])
    history = client.get(f"/learners/{LEARNER}/learning-sessions/{session_id}/history", headers=student)
    assert [message["role"] for message in history.json()["messages"]] == ["user", "assistant"]

    url = f"/learners/{LEARNER}/history/export"
    exported = client.get(url, headers=teacher, params={"format": "json"})
    assert exported.status_code == 200, exported.text
    transcript = next(item for item in exported.json()["sessions"]
                      if item["session_id"] == session_id)["transcript"]
    assert [(row["source_id"], row["author_role"]) for row in transcript] == [
        (first["student_source_id"], "student"), (first["assistant_source_id"], "assistant")]
    markdown = client.get(url, headers=teacher, params={"format": "md"}).text
    assert "люблю про него задачи" in markdown and "разрежем пиццу" in markdown

    erased = client.post(f"/learners/{LEARNER}/memory/erase", headers=teacher,
                         json={"confirm_learner_id": LEARNER})
    assert erased.status_code == 200, erased.text
    assert _turns(store, session_id) == [] and _sources(store, session_id) == []
    after = client.get(url, headers=teacher, params={"format": "json"}).text
    assert "разрежем пиццу" not in after and "люблю про него задачи" not in after
    recall = client.get(CONTEXT_URL, headers=student, params={"q": "хомяк"}).json()["recall"]
    assert recall["source_ids"] == [] and recall["system_text"] == ""
    assert client.post(_exchange_url(session_id), headers=student, json=_body()).status_code == 404


def test_concurrent_retries_store_one_turn_with_one_reply(unified_store, accounts):  # noqa: F811
    store = unified_store
    session_id = new_session(store, accounts)

    def record(reply):
        try:
            return reply, store.record_chat_exchange(
                session_id, LEARNER, "race-1", STUDENT_TEXT, reply, accounts.student["id"])
        except MemoryIdempotencyConflict:
            return reply, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(record, ["Ответ А", "Ответ Б"] * 3))
    created = [(reply, row) for reply, row in results if row and not row["replayed"]]
    assert len(created) == 1
    winner = created[0][0]
    assert all((row is not None) == (reply == winner) for reply, row in results)
    assert _sources(store, session_id) == [("student", STUDENT_TEXT), ("assistant", winner)]
