"""Real disposable-PostgreSQL tests for the unified memory switch and read API."""
from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from local_app.api import create_app
from local_app.auth import hash_password
from local_app.config import Settings
from local_app.memory_response_journal import MemoryResponseJournal, database_fingerprint
from local_app.memory_service import MemoryWorker
from local_app.rag import RagService
from local_app.unified_memory import UnifiedMemoryService
from tests.test_learner_history_export import _headers
from tests.test_lesson_summary_continuity import SCRIPTED_LESSON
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
    exchange,
    new_session,
    seeded_completed_session,
    unified_store,  # noqa: F401
)


class CaptureLessonRuntime(FakeRuntime):
    def __init__(self, settings, replies):
        super().__init__()
        self.settings = settings
        self.context_tokens = settings.context_tokens
        self.replies = list(replies)
        self.chat_calls = []

    def chat(self, messages, response_format=None, max_output_tokens=None, **kwargs):
        if response_format is not None:
            return {
                "done": True,
                "message": {"role": "assistant", "content": json.dumps({"candidates": []})},
                "prompt_eval_count": 10,
                "eval_count": 10,
            }
        self.chat_calls.append(messages)
        return {
            "done": True,
            "message": {"role": "assistant", "content": self.replies.pop(0)},
            "prompt_eval_count": 30,
            "eval_count": 50,
        }


class InspectableGuidedRag(RagService):
    def __init__(self, store, runtime, settings):
        super().__init__(store=store, runtime=runtime, settings=settings)
        self.guided_calls = []

    def guided_lesson_answer(self, history, *, profile, lesson_text, guided_mode, stage,
                             preferences=None, fast_memory_text=None, trace=None):
        self.guided_calls.append({
            "history": history,
            "profile": profile,
            "lesson_text": lesson_text,
            "guided_mode": guided_mode,
            "stage": stage,
            "fast_memory_text": fast_memory_text,
        })
        return {
            "id": None,
            "object": "chat.completion",
            "created": None,
            "model": "fake",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Начнём разминку."}, "finish_reason": "stop"}],
            "citations": [],
            "sources": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "answer_routing": {"backend": "local", "reason": "guided_lesson", "stage": stage, "next_stage": "warmup"},
            "_lesson_stage": "warmup",
        }


def test_read_api_endpoints_with_real_postgres(unified_store, accounts):  # noqa: F811
    store = unified_store
    teacher_id = accounts.teacher["id"]
    service = build_service(store, accounts, model_call=RecordingModelCall())

    # Seed two completed sessions so error_pattern candidate can cite two student quotes with source_refs text.
    first_session = seeded_completed_session(store, accounts)
    processed = service.process_session(LEARNER, teacher_id, first_session, request_id="t7-pg-proc-1")
    assert processed["personal_changes"]  # "хомяки" applied durable interest with evidence

    # Insert an accepted error_pattern candidate whose source_refs include raw student text,
    # plus a teacher-owned session for recall and an approved lesson plan for context_documents.
    first_src = store.unified_session_snapshot(LEARNER, first_session)["sources"][0]
    err_candidate = store.insert_academic_candidate(
        LEARNER,
        category="error_pattern",
        proposed_value={"topic_id": TOPIC, "error_tag": "путает числитель и знаменатель"},
        source_refs=[{
            "kind": "conversation_source",
            "source_id": first_src["source_id"],
            "author_role": "student",
            "session_id": first_session,
            "text": "СЕКРЕТНАЯ ЦИТАТА ОШИБКИ",
        }],
        session_id=first_session,
    )
    listing = service.list_changes(LEARNER, teacher_id)
    service.review_changes(
        LEARNER, teacher_id, expected_revision=listing["revision"],
        request_id="t7-pg-accept-err",
        actions=[{"id": err_candidate["id"], "action": "accept"}],
    )

    lesson = service.save_lesson(
        LEARNER, teacher_id, topic_id=TOPIC, minutes=20,
        lesson_text=LESSON_TEXT, answers_text="24 × 3 = 72",
        validation=VALIDATION, request_id="t7-pg-lesson-1", memory_revision=None,
    )
    service.confirm_lesson(LEARNER, teacher_id, lesson["lesson_id"],
                           expected_revision=1, request_id="t7-pg-confirm-1")

    lesson_session = new_session(store, accounts)
    service.attach_lesson(LEARNER, teacher_id, lesson_session, lesson["lesson_id"],
                          request_id="t7-pg-attach-1")
    exchange(store, accounts, lesson_session, "l1", "Решил первый пример 24 × 3 = 72.", "Молодец!")
    store.complete_learning_session(lesson_session, LEARNER, accounts.student["id"])

    # Seed teacher's own conversation session to prove student preview does NOT leak teacher messages.
    teacher_session = new_session(store, accounts, actor=teacher_id)
    store.reserve_chat_message(
        teacher_session, LEARNER, "t-msg-1",
        "Запомни: на прошлом разборе ученик сравнивал дроби с аквариумами.",
        teacher_id, author_role="teacher",
    )
    store.complete_chat_message(teacher_session, "t-msg-1", "Записал заметку о дробях и аквариумах.")

    settings = Settings(database_url=store.dsn, context_tokens=16384, personal_memory_enabled=True)
    runtime = CaptureLessonRuntime(settings, [])
    client = TestClient(create_app(settings=settings, store=store, runtime=runtime))
    teacher_headers = _headers(client, accounts.teacher, accounts.password)
    student_headers = _headers(client, accounts.student, accounts.password)
    outsider_headers = _headers(client, accounts.outsider, accounts.password)

    # Before processing the lesson session, previous-lesson is None.
    assert client.get(f"/learners/{LEARNER}/previous-lesson", headers=teacher_headers).json() is None

    # Process the completed lesson session -> previous-lesson becomes available.
    service.process_session(LEARNER, teacher_id, lesson_session, request_id="t7-pg-proc-2")
    prev_resp = client.get(f"/learners/{LEARNER}/previous-lesson", headers=teacher_headers)
    assert prev_resp.status_code == 200, prev_resp.text
    prev_data = prev_resp.json()
    assert prev_data["next_step"] == "решить задачу 3"
    assert prev_data["review_focus"] == "кратное сравнение"
    assert prev_data["source_ref"]["lesson_id"] == lesson["lesson_id"]
    assert client.get(f"/learners/{LEARNER}/previous-lesson", headers=student_headers).status_code == 403
    assert client.get(f"/learners/{LEARNER}/previous-lesson", headers=outsider_headers).status_code == 403

    # fast-memory: teacher gets full projection; student gets student projection without teacher fields / ref texts.
    fast_t = client.get(f"/learners/{LEARNER}/fast-memory", headers=teacher_headers,
                        params={"learning_session_id": lesson_session})
    assert fast_t.status_code == 200, fast_t.text
    fast_t_json = fast_t.json()
    assert fast_t_json["session"]["session_id"] == lesson_session
    assert fast_t_json["learning"]["confirmed_observations"]
    assert fast_t_json["learning"]["errors"]
    assert "СЕКРЕТНАЯ ЦИТАТА ОШИБКИ" in json.dumps(fast_t_json, ensure_ascii=False)
    assert "У меня есть хомяк" in json.dumps(fast_t_json, ensure_ascii=False)

    fast_s = client.get(f"/learners/{LEARNER}/fast-memory", headers=student_headers,
                        params={"learning_session_id": lesson_session})
    assert fast_s.status_code == 200, fast_s.text
    fast_s_json = fast_s.json()
    assert fast_s_json["session"]["session_id"] == lesson_session
    assert any(item["value"] == "хомяки" for item in fast_s_json["personal"]["interests"])
    assert "confirmed_observations" not in fast_s_json["learning"]
    assert "errors" not in fast_s_json["learning"]
    assert "help" not in fast_s_json["learning"]
    assert "evidence" not in json.dumps(fast_s_json, ensure_ascii=False)
    assert "СЕКРЕТНАЯ ЦИТАТА ОШИБКИ" not in json.dumps(fast_s_json, ensure_ascii=False)
    assert "У меня есть хомяк" not in json.dumps(fast_s_json, ensure_ascii=False)
    assert client.get(f"/learners/{LEARNER}/fast-memory", headers=outsider_headers).status_code == 403
    assert client.get(f"/learners/{LEARNER}/fast-memory", headers=teacher_headers,
                      params={"learning_session_id": "not-a-uuid"}).status_code == 404

    # recall: teacher previews the linked student's recall with student_audience=True and chat budget rules.
    recall_resp = client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher_headers,
                             params={"q": "хомяк"})
    assert recall_resp.status_code == 200, recall_resp.text
    recall_data = recall_resp.json()
    assert recall_data["student_account_id"] == str(accounts.student["id"])
    assert "У меня есть хомяк" in recall_data["text"]
    assert "аквариумами" not in recall_data["text"]
    assert recall_data["source_ids"]
    assert recall_data["diagnostics"]["budget_bytes"] == 12000
    assert recall_data["budget"] == {"requested": None, "applied": 12000}

    plan_resp = client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher_headers,
                           params={"q": "дроби"})
    assert plan_resp.status_code == 200, plan_resp.text
    plan_data = plan_resp.json()
    assert "аквариумами" not in plan_data["text"]
    assert plan_data["context_documents"]
    assert plan_data["context_documents"][0]["lesson_id"] == lesson["lesson_id"]
    assert "подсказка учителю" not in plan_data["context_documents"][0]["text"]
    assert "1/2 больше" not in plan_data["context_documents"][0]["text"]

    capped = client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher_headers,
                        params={"q": "хомяк", "budget": 50000})
    assert capped.status_code == 200 and capped.json()["budget"] == {"requested": 50000, "applied": 12000}
    assert client.get(f"/learners/{LEARNER}/memory/recall", headers=student_headers,
                      params={"q": "хомяк"}).status_code == 403
    assert client.get(f"/learners/{LEARNER}/memory/recall", headers=outsider_headers,
                      params={"q": "хомяк"}).status_code == 403

    # Disabled app -> 503 on all three endpoints for authorized callers, 403 for unauthorized.
    off_settings = Settings(database_url=store.dsn, context_tokens=16384, personal_memory_enabled=False)
    off_client = TestClient(create_app(settings=off_settings, store=store,
                                       runtime=CaptureLessonRuntime(off_settings, [])))
    assert off_client.get(f"/learners/{LEARNER}/fast-memory", headers=teacher_headers).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/fast-memory", headers=student_headers).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/previous-lesson", headers=teacher_headers).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher_headers,
                          params={"q": "аквариумы"}).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/fast-memory", headers=outsider_headers).status_code == 403
    assert off_client.get(f"/learners/{LEARNER}/previous-lesson", headers=student_headers).status_code == 403
    assert off_client.get(f"/learners/{LEARNER}/memory/recall", headers=student_headers,
                          params={"q": "аквариумы"}).status_code == 403


def test_disabled_memory_paths_end_to_end_with_real_postgres(unified_store, accounts, tmp_path):  # noqa: F811
    store = unified_store
    teacher_id = accounts.teacher["id"]
    service = build_service(store, accounts, model_call=RecordingModelCall())

    # Seed previous lesson summary and durable personal fact so we prove none of it is read when disabled.
    prev_session = seeded_completed_session(store, accounts)
    lesson = service.save_lesson(
        LEARNER, teacher_id, topic_id=TOPIC, minutes=20,
        lesson_text=LESSON_TEXT, answers_text="24 × 3 = 72",
        validation=VALIDATION, request_id="t7-off-lesson-1", memory_revision=None,
    )
    service.confirm_lesson(LEARNER, teacher_id, lesson["lesson_id"],
                           expected_revision=1, request_id="t7-off-confirm-1")
    active_session = new_session(store, accounts)
    service.attach_lesson(LEARNER, teacher_id, active_session, lesson["lesson_id"],
                          request_id="t7-off-attach-1")
    service.process_session(LEARNER, teacher_id, prev_session, request_id="t7-off-proc-prev")
    # Attach lesson also to prev_session summary? Attach on active_session is enough for fast_memory,
    # let's attach a completed lesson session too for previous_lesson_context!
    completed_with_lesson = new_session(store, accounts)
    service.attach_lesson(LEARNER, teacher_id, completed_with_lesson, lesson["lesson_id"],
                          request_id="t7-off-attach-prev")
    exchange(store, accounts, completed_with_lesson, "pl-1", "У меня есть хомяк, люблю задачи про хомяка.", "Отлично!")
    store.complete_learning_session(completed_with_lesson, LEARNER, accounts.student["id"])
    service.process_session(LEARNER, teacher_id, completed_with_lesson, request_id="t7-off-proc-lesson")
    assert service.previous_lesson_context(LEARNER, teacher_id) is not None

    off_settings = Settings(
        database_url=store.dsn,
        context_tokens=16384,
        personal_memory_enabled=False,
        memory_response_journal_path=str(tmp_path / "worker.sqlite3"),
        chat_response_journal_path=str(tmp_path / "chat.sqlite3"),
    )
    runtime = CaptureLessonRuntime(off_settings, [SCRIPTED_LESSON])
    rag = InspectableGuidedRag(store, runtime, off_settings)
    client = TestClient(create_app(settings=off_settings, store=store, runtime=runtime, rag_service=rag))
    teacher_headers = _headers(client, accounts.teacher, accounts.password)
    student_headers = _headers(client, accounts.student, accounts.password)

    # 1. Guided lesson runs from the lesson only, without fast_memory or card profile; K1 messages written.
    guided_reply = client.post("/v1/chat/completions", headers=student_headers, json={
        "learning_session_id": active_session,
        "client_message_id": "t7-off-guided-1",
        "messages": [{"role": "user", "content": "Помоги решить пример"}],
        "metadata": {"lesson_mode": "guided"},
    })
    assert guided_reply.status_code == 200, guided_reply.text
    guided_call = rag.guided_calls[-1]
    assert guided_call["profile"] == {}
    assert "хомяки" not in (guided_call["fast_memory_text"] or "")
    assert "аквариумы" not in (guided_call["fast_memory_text"] or "")
    assert "Задание 1: Сравни 1/2 и 1/3." in guided_call["fast_memory_text"]
    assert [row["content"] for row in store.list_learning_messages(active_session)] == [
        "Помоги решить пример", "Начнём разминку."
    ]

    # 2. Explicit /process -> 503 "personal memory is disabled".
    proc_resp = client.post(
        f"/learners/{LEARNER}/learning-sessions/{active_session}/process",
        headers=teacher_headers,
        json={"client_request_id": "t7-off-explicit-proc"},
    )
    assert proc_resp.status_code == 503
    assert proc_resp.json()["detail"] == "personal memory is disabled"

    # 3. Completion succeeds, reports session_processing_status="disabled", enqueues no session_process job.
    complete_resp = client.post(f"/learning-sessions/{active_session}/complete", headers=student_headers)
    assert complete_resp.status_code == 202, complete_resp.text
    assert complete_resp.json()["session_processing_status"] == "disabled"
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) AS n FROM teachcopilot.memory_jobs WHERE learner_id=%s AND kind='session_process'",
            (LEARNER,),
        )
        assert cur.fetchone()["n"] == 0

    # 4. Lesson generation with flag off omits fast_memory, previous_lesson, and card interests/goal.
    queued = client.post(
        f"/learners/{LEARNER}/lessons",
        headers=teacher_headers,
        json={"topic_id": TOPIC, "minutes": 20, "client_request_id": "t7-off-gen-1"},
    )
    assert queued.status_code == 202, queued.text
    job_id = queued.json()["job_id"]
    worker = MemoryWorker(
        store,
        runtime,
        response_journal=MemoryResponseJournal(
            off_settings.memory_response_journal_path,
            database_identity=database_fingerprint(store.dsn),
        ),
    )
    # Drain any legacy memory_update jobs or wait until our lesson_generate job runs.
    finished = None
    for _ in range(10):
        step = worker.run_once()
        if step is None:
            break
        if str(step["id"]) == str(job_id):
            finished = step
            break
    assert finished is not None and finished["status"] == "completed", finished
    gen_prompt = "\n".join(msg["content"] for msg in runtime.chat_calls[-1])
    assert "хомяки" not in gen_prompt
    assert "аквариумы" not in gen_prompt  # from demo-nika-04 card interests
    assert "Предыдущий завершённый урок" not in gen_prompt
    assert "решить задачу 3" not in gen_prompt
    assert finished["result"]["fast_memory_diagnostics"] is None
    assert finished["result"]["previous_lesson_summary_ref"] is None
    assert finished["result"]["memory_revision"] is None


def test_teacher_recall_preview_postgres_student_scope_and_errors(unified_store, accounts):  # noqa: F811
    store = unified_store
    teacher_id = accounts.teacher["id"]
    student_id = accounts.student["id"]

    student_session = new_session(store, accounts, actor=student_id)
    exchange(store, accounts, student_session, "stu-pizza-1",
             "К1-МАРКЕР пицца с ананасом для задач по дробям.",
             "Запомнил про пиццу.")

    teacher_session = new_session(store, accounts, actor=teacher_id)
    store.reserve_chat_message(
        teacher_session, LEARNER, "tea-pizza-1",
        "УЧИТЕЛЬ-МАРКЕР пицца только для заметки преподавателя.",
        teacher_id, author_role="teacher",
    )
    store.complete_chat_message(teacher_session, "tea-pizza-1", "Записал заметку преподавателя.")

    settings = Settings(database_url=store.dsn, context_tokens=16384, personal_memory_enabled=True)
    runtime = CaptureLessonRuntime(settings, [])
    client = TestClient(create_app(settings=settings, store=store, runtime=runtime))
    teacher_headers = _headers(client, accounts.teacher, accounts.password)
    student_headers = _headers(client, accounts.student, accounts.password)
    url = f"/learners/{LEARNER}/memory/recall"
    params = {"q": "пицца"}

    response = client.get(url, headers=teacher_headers, params=params)
    assert response.status_code == 200, response.text
    preview = response.json()
    assert "К1-МАРКЕР пицца" in preview["text"]
    assert "УЧИТЕЛЬ-МАРКЕР" not in preview["text"]
    assert preview["student_account_id"] == str(student_id)
    assert preview["source_ids"]
    student_direct = UnifiedMemoryService(store, runtime).recall(
        LEARNER, student_id, params["q"], budget_bytes=preview["budget"]["applied"],
    )
    for field in ("text", "source_ids", "sources", "eligible_source_ids"):
        assert preview[field] == student_direct[field]

    assert client.get(f"/learners/{OTHER_LEARNER}/memory/recall",
                      headers=teacher_headers, params=params).status_code == 404
    other_student = store.create_student_account(
        "other-student-t7@synthetic.test", "Other Student",
        hash_password(accounts.password), OTHER_LEARNER, teacher_id,
    )

    for invalid_id in (str(other_student["id"]), str(teacher_id), "not-a-uuid", "   "):
        assert client.get(url, headers=teacher_headers,
                          params={**params, "student_account_id": invalid_id}).status_code == 422
    assert client.get(url, headers=student_headers, params=params).status_code == 403

    # Learner with multiple student accounts -> 409 without student_account_id, 200 when selected.
    second_student = store.create_student_account(
        "second-student-t7@synthetic.test", "Second Student",
        hash_password(accounts.password), LEARNER, teacher_id,
    )
    second_session = store.create_learning_session(LEARNER, second_student["id"], TOPIC)
    store.reserve_chat_message(
        second_session["id"], LEARNER, "stu2-pizza-1",
        "ВТОРОЙ-СТУДЕНТ паста вместо пиццы.",
        second_student["id"],
    )
    store.complete_chat_message(second_session["id"], "stu2-pizza-1", "Записал про пасту.")

    assert client.get(url, headers=teacher_headers, params=params).status_code == 409
    picked = client.get(
        url,
        headers=teacher_headers,
        params={"q": "паста", "student_account_id": str(second_student["id"])},
    )
    assert picked.status_code == 200, picked.text
    assert picked.json()["student_account_id"] == str(second_student["id"])
    assert "ВТОРОЙ-СТУДЕНТ паста" in picked.json()["text"]
    assert "К1-МАРКЕР пицца" not in picked.json()["text"]
