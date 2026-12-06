"""Regression tests for the unified memory switch, graph channel defaults, and read API."""
from __future__ import annotations

from copy import deepcopy
import json
import logging
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from local_app.api import create_app
from local_app.config import Settings
from local_app.memory_service import MemoryWorker
from local_app.unified_memory import UnifiedMemoryService
from tests.test_local_api import auth, token
from tests.test_personal_graph_integration import Journal
from tests.test_unified_app_api import (
    FOREIGN_LEARNER,
    LEARNER,
    LESSON_TEXT,
    STUDENT_EMAIL,
    TEACHER_EMAIL,
    FakeUnifiedMemory,
    GuidedRag,
    SpyRag,
    UnifiedStore,
)


OTHER_TEACHER_EMAIL = "other-teacher.t7@example.test"
OTHER_STUDENT_EMAIL = "other-student.t7@example.test"


class RichFakeUnifiedMemory(FakeUnifiedMemory):
    """FakeUnifiedMemory with realistic teacher/student fast-memory, previous lesson, and recall."""

    def __init__(self, store=None):
        super().__init__(store)
        self.fast_calls = []
        self.previous_calls = []
        self.recall_calls = []
        self.previous_lesson = {
            "completed_on": "2026-12-01",
            "topic_id": "math",
            "next_step": "Решить задачи на умножение с нулём.",
            "review_focus": "Порядок разрядов",
            "source_ref": {
                "kind": "unified_summary_version",
                "summary_id": "sum-prev-1",
                "session_id": "sess-prev-1",
                "lesson_id": "lesson-prev-1",
            },
        }
        self.recall_response = {
            "method": "conversation_retrieval",
            "text": "Ученик: Я люблю задачи про аквариумы.",
            "system_text": "Ученик: Я люблю задачи про аквариумы.",
            "sources": [{"source_id": "src-1", "role": "user", "text": "Я люблю задачи про аквариумы."}],
            "source_ids": ["src-1"],
            "evidence_ids": ["src-1"],
            "retrieved_source_ids": ["src-1"],
            "eligible_source_ids": ["src-1", "src-2"],
            "context_documents": [{"kind": "lesson_plan", "lesson_id": "lesson-1", "text": "План"}],
            "diagnostics": {"chunk_count": 2, "matched_chunk_count": 1, "selected_hit_count": 1},
        }

    def previous_lesson_context(self, learner_id, actor_id):
        self._check_access(learner_id, actor_id)
        self.previous_calls.append((learner_id, actor_id))
        return deepcopy(self.previous_lesson)

    def fast_memory(self, learner_id, actor_id, *, session_id=None):
        self._check_access(learner_id, actor_id)
        self.fast_calls.append((learner_id, actor_id, session_id))
        base = super().fast_memory(learner_id, actor_id, session_id=session_id)
        base["personal"]["interests"][0]["evidence"] = [
            {"source_id": "src-e1", "text": "СЕКРЕТНАЯ ЦИТАТА ИНТЕРЕСА"}
        ]
        base["personal"]["interests"][0]["source_refs"].append(
            {"kind": "conversation_source", "source_id": "src-e1", "text": "ЦИТАТА В REF ИНТЕРЕСА"}
        )
        base["personal"]["interests"][0]["confirmations"] = [
            {
                "change_id": "chg-conf-1",
                "event_at": "2026-12-01T10:00:00Z",
                "source_refs": [{"kind": "conversation_source", "source_id": "src-c1", "text": "ЦИТАТА В CONFIRM"}],
            }
        ]
        base["learning"]["goals"].append({
            "topic_id": "math",
            "goal": "Освоить умножение в столбик",
            "origin": "teacher_accepted_candidate",
            "source_refs": [
                {"kind": "academic_candidate", "candidate_id": "cand-goal-1"},
                {"kind": "conversation_source", "source_id": "src-g1", "text": "ЦИТАТА ИЗ ДИАЛОГА ЦЕЛИ"},
            ],
        })
        base["learning"]["confirmed_observations"] = [{
            "topic_id": "math",
            "status": "learning",
            "notes": "Секретная заметка учителя про темп.",
            "origin": "teacher_accepted_candidate",
            "source_refs": [{"kind": "conversation_source", "source_id": "src-o1", "text": "ЦИТАТА НАБЛЮДЕНИЯ"}],
        }]
        base["learning"]["errors"].append({
            "topic_id": "math",
            "error_tag": "пропускает ноль в разряде",
            "origin": "teacher_accepted_candidate",
            "source_refs": [
                {"kind": "academic_candidate", "candidate_id": "cand-err-1"},
                {"kind": "conversation_source", "source_id": "src-err-1", "text": "ЦИТАТА ОШИБКИ УЧЕНИКА"},
            ],
        })
        base["learning"]["unfinished"] = {
            "lesson_id": "lesson-1",
            "stage": "practice",
            "pending_task_id": "lesson-1:p1",
            "completed_task_ids": [],
            "source_refs": [{"kind": "unified_lesson_state", "session_id": session_id or "s-1", "text": "СКРЫТЫЙ ТЕКСТ"}],
        }
        return base

    def recall(self, learner_id, actor_id, query, *, session_id=None, budget_bytes=4000, time_filter=None):
        self._check_access(learner_id, actor_id)
        self.recall_calls.append((learner_id, actor_id, query, budget_bytes))
        result = deepcopy(self.recall_response)
        result["diagnostics"]["budget_bytes"] = budget_bytes
        return result

    def recall_preview(self, learner_id, teacher_id, student_account_id, query, budget_bytes=4000):
        self._check_access(learner_id, teacher_id)
        self.recall_calls.append(("preview", learner_id, teacher_id, student_account_id, query, budget_bytes))
        result = deepcopy(self.recall_response)
        result["student_account_id"] = student_account_id or "student-unified"
        result["diagnostics"]["budget_bytes"] = budget_bytes
        return result


class WorkerTestStore:
    def __init__(self, card):
        self.card = deepcopy(card)
        self.jobs = {}
        self.next_claim = []
        self.heartbeats = []

    def get_card(self, learner_id):
        return deepcopy(self.card)

    def catalog(self):
        return {"math": {"title_ru": "Математика"}}

    def enqueue_memory_job(self, learner_id, topic_id, kind, payload=None, actor_id="system", **kwargs):
        job_id = f"job-{len(self.jobs) + 1}"
        job = {
            "id": job_id, "job_id": job_id, "learner_id": learner_id, "topic_id": topic_id,
            "kind": kind, "payload": deepcopy(payload or {}), "actor_id": actor_id,
            "method": kwargs.get("method", "tail"), "provider": kwargs.get("provider", "local"),
            "status": "queued", "result": None, "error": None,
        }
        self.jobs[job_id] = job
        return deepcopy(job)

    def claim_memory_job(self, worker_id, lease_seconds=600):
        if not self.next_claim:
            return None
        job = self.jobs[self.next_claim.pop(0)]
        job["status"] = "running"
        return deepcopy(job)

    def heartbeat_memory_job(self, job_id, worker_id, lease_seconds=600):
        self.heartbeats.append(job_id)
        return True

    def start_memory_job_call(self, job_id, worker_id):
        pass

    def finish_memory_job(self, job_id, **kwargs):
        job = self.jobs[job_id]
        if kwargs.get("error"):
            job["status"] = "failed"
            job["error"] = deepcopy(kwargs["error"])
        else:
            job["status"] = "completed"
            job["result"] = deepcopy(kwargs.get("result"))
        return deepcopy(job)

    def get_memory_job(self, job_id):
        return deepcopy(self.jobs[job_id])


class WorkerTestRuntime:
    def __init__(self, replies, *, settings):
        self.replies = list(replies)
        self.settings = settings
        self.chat_calls = []

    def chat(self, messages, response_format=None, max_output_tokens=None, **kwargs):
        self.chat_calls.append({"messages": deepcopy(messages), "max_output_tokens": max_output_tokens})
        return {"done": True, "message": {"role": "assistant", "content": self.replies.pop(0)},
                "prompt_eval_count": 20, "eval_count": 40}


def _make_t7_api(*, settings=None, rag=None, facade=None, context_tokens=16384):
    if settings is None:
        settings = Settings(database_url="", context_tokens=context_tokens)
    store = UnifiedStore()
    store.add_account("teacher-unified", TEACHER_EMAIL, "teacher", LEARNER)
    store.add_account("student-unified", STUDENT_EMAIL, "student", LEARNER)
    store.add_account("other-teacher", OTHER_TEACHER_EMAIL, "teacher", FOREIGN_LEARNER)
    store.add_account("other-student", OTHER_STUDENT_EMAIL, "student", FOREIGN_LEARNER)
    fake = facade if facade is not None else RichFakeUnifiedMemory(store)
    runtime = SimpleNamespace(settings=settings, context_tokens=getattr(settings, "context_tokens", context_tokens))
    app = create_app(
        settings=settings,
        store=store,
        runtime=runtime,
        rag_service=rag or GuidedRag(),
        chat_response_journal=Journal(),
        unified_memory_factory=lambda s, r: fake,
    )
    client = TestClient(app, raise_server_exceptions=False)
    return (
        client,
        store,
        fake,
        auth(token(client, TEACHER_EMAIL)),
        auth(token(client, STUDENT_EMAIL)),
        auth(token(client, OTHER_TEACHER_EMAIL)),
        auth(token(client, OTHER_STUDENT_EMAIL)),
    )


def test_api_flag_helper_uses_settings_default_true_everywhere():
    store = UnifiedStore()
    store.add_account("teacher-unified", TEACHER_EMAIL, "teacher", LEARNER)
    store.add_account("student-unified", STUDENT_EMAIL, "student", LEARNER)
    app = create_app(
        settings=SimpleNamespace(),
        store=store,
        runtime=SimpleNamespace(),
        rag_service=SpyRag(),
        chat_response_journal=Journal(),
        unified_memory_factory=lambda s, r: RichFakeUnifiedMemory(store),
    )
    client = TestClient(app)
    teacher_headers = auth(token(client, TEACHER_EMAIL))
    me = client.get("/auth/me", headers=teacher_headers)
    assert me.status_code == 200
    features = me.json()["features"]
    assert features["personal_memory"] is True
    assert features["session_summaries"] is True
    assert features["conversation_memory_in_responses"] is True
    mem = client.get(f"/learners/{LEARNER}/memory", headers=teacher_headers)
    assert mem.status_code == 200
    assert mem.json()["default_method"] == "personal_memory"


def test_disabled_memory_chat_skips_memory_and_writes_k1_archive():
    settings = Settings(database_url="", personal_memory_enabled=False)
    rag = SpyRag()
    client, store, fake, _, student, _, _ = _make_t7_api(settings=settings, rag=rag)
    session = client.post(
        f"/learners/{LEARNER}/learning-sessions", headers=student, json={"topic_id": "math"}
    ).json()["learning_session_id"]

    reply = client.post("/v1/chat/completions", headers=student, json={
        "learning_session_id": session,
        "client_message_id": "free-off-1",
        "messages": [{"role": "user", "content": "привет, расскажи про дроби"}],
    })
    assert reply.status_code == 200, reply.text
    assert fake.fast_calls == []
    kwargs = rag.calls[-1]["kwargs"]
    assert kwargs["profile"] == {}
    assert kwargs["memory_context"] == {"text": "", "sources": []}
    assert kwargs["fast_memory_context"] is None
    assert [row["content"] for row in store.turns[session]] == ["привет, расскажи про дроби", "Обычный ответ"]

    explicit = client.post("/v1/chat/completions", headers=student, json={
        "learning_session_id": session,
        "client_message_id": "free-off-2",
        "metadata": {"memory_method": "personal_memory"},
        "messages": [{"role": "user", "content": "вспомни"}],
    })
    assert explicit.status_code == 503


def test_disabled_memory_guided_lesson_runs_from_lesson_without_fast_memory_or_card():
    settings = Settings(database_url="", personal_memory_enabled=False)
    rag = GuidedRag()
    client, store, fake, teacher, student, _, _ = _make_t7_api(settings=settings, rag=rag)
    saved = fake.save_lesson(
        LEARNER, "teacher-unified", topic_id="math", minutes=20,
        lesson_text=LESSON_TEXT, answers_text="24 × 3 = 72",
        validation={"ok": True, "problems": []}, request_id="r1", memory_revision=None,
    )
    fake.confirm_lesson(LEARNER, "teacher-unified", saved["lesson_id"], expected_revision=1, request_id="c1")
    session = client.post(
        f"/learners/{LEARNER}/learning-sessions", headers=student, json={"topic_id": "math"}
    ).json()["learning_session_id"]
    fake.attach_lesson(LEARNER, "teacher-unified", session, saved["lesson_id"], request_id="a1")

    reply = client.post("/v1/chat/completions", headers=student, json={
        "learning_session_id": session,
        "client_message_id": "guided-off-1",
        "messages": [{"role": "user", "content": "помоги начать"}],
        "metadata": {"lesson_mode": "guided"},
    })
    assert reply.status_code == 200, reply.text
    assert fake.fast_calls == []
    call = rag.guided_calls[-1]
    assert call["profile"] == {}
    assert "космос" not in (call["fast_memory_text"] or "")
    assert "короткие примеры" not in (call["fast_memory_text"] or "")
    # Task catalog from the lesson itself still guides the step; raw K1 archive still stores the turn.
    assert "Задание 1: 24 × 3 = ?" in call["fast_memory_text"]
    assert [row["content"] for row in store.turns[session]] == ["помоги начать", "Реши первый пример: 24 × 3."]


def test_disabled_memory_completion_skips_session_process_and_reports_disabled():
    settings = Settings(database_url="", personal_memory_enabled=False)
    client, store, fake, _, student, _, _ = _make_t7_api(settings=settings)
    session = client.post(
        f"/learners/{LEARNER}/learning-sessions", headers=student, json={"topic_id": "math"}
    ).json()["learning_session_id"]

    completed = client.post(f"/learning-sessions/{session}/complete", headers=student)
    assert completed.status_code == 202, completed.text
    assert completed.json()["status"] == "completed"
    assert completed.json()["session_processing_status"] == "disabled"
    assert not [job for job in store.memory_jobs.values() if job["kind"] == "session_process"]


def test_disabled_memory_explicit_process_returns_503():
    settings = Settings(database_url="", personal_memory_enabled=False)
    client, store, fake, teacher, student, _, _ = _make_t7_api(settings=settings)
    session = client.post(
        f"/learners/{LEARNER}/learning-sessions", headers=student, json={"topic_id": "math"}
    ).json()["learning_session_id"]

    for headers in (teacher, student):
        resp = client.post(
            f"/learners/{LEARNER}/learning-sessions/{session}/process",
            headers=headers,
            json={"client_request_id": "proc-off-1"},
        )
        assert resp.status_code == 503
        assert resp.json()["detail"] == "personal memory is disabled"
    assert not [job for job in store.memory_jobs.values() if job["kind"] == "session_process"]


def test_disabled_memory_lesson_generation_omits_fast_memory_previous_lesson_and_card_memory():
    settings = Settings(database_url="", personal_memory_enabled=False)
    card = {
        "learner_id": LEARNER,
        "grade": 4,
        "language": "russian",
        "interests": ["роботы из карточки"],
        "rag_context": {"current_goal": {"topic_id": "math", "goal": "секретная цель из карточки"}},
    }
    store = WorkerTestStore(card)
    fake = RichFakeUnifiedMemory(store)
    runtime = WorkerTestRuntime([LESSON_TEXT], settings=settings)
    worker = MemoryWorker(store, runtime, unified_memory_factory=lambda s, r, model_call=None: fake)

    store.enqueue_memory_job(
        LEARNER, "math", "lesson_generate",
        payload={"topic_id": "math", "minutes": 20, "client_request_id": "gen-off-1"},
        actor_id="teacher-unified",
    )
    store.next_claim = ["job-1"]
    finished = worker.run_once()
    assert finished["status"] == "completed", finished.get("error")
    assert fake.fast_calls == []
    assert fake.previous_calls == []
    prompt_messages = runtime.chat_calls[0]["messages"]
    combined = "\n".join(msg["content"] for msg in prompt_messages)
    assert "космос" not in combined
    assert "страшные истории" not in combined
    assert "роботы из карточки" not in combined
    assert "секретная цель из карточки" not in combined
    assert "Предыдущий завершённый урок" not in combined
    assert "Решить задачи на умножение с нулём" not in combined
    assert finished["result"]["fast_memory_diagnostics"] is None
    assert finished["result"]["previous_lesson_summary_ref"] is None
    assert finished["result"]["memory_revision"] is None


def test_disabled_memory_worker_refuses_queued_session_process():
    settings = Settings(database_url="", personal_memory_enabled=False)
    store = WorkerTestStore({"learner_id": LEARNER})
    fake = RichFakeUnifiedMemory(store)
    runtime = WorkerTestRuntime([], settings=settings)
    worker = MemoryWorker(store, runtime, unified_memory_factory=lambda s, r, model_call=None: fake)
    store.enqueue_memory_job(
        LEARNER, "math", "session_process",
        payload={"learning_session_id": "s-1", "client_request_id": "proc-1"},
        actor_id="teacher-unified",
    )
    store.next_claim = ["job-1"]
    finished = worker.run_once()
    assert finished["status"] == "failed"
    assert finished["error"]["message"] == "personal_memory_disabled"
    assert not [c for c in fake.calls if c[0] == "process_session"]


def test_memory_graph_channel_follows_experimental_flag_and_warns_without_it(monkeypatch, caplog):
    default_settings = Settings()
    assert default_settings.experimental_personal_graph_enabled is False
    assert default_settings.memory_graph_channel is False

    exp_settings = Settings(experimental_personal_graph_enabled=True, context_tokens=16384)
    assert exp_settings.memory_graph_channel is True

    exp_off_channel = Settings(experimental_personal_graph_enabled=True, memory_graph_channel=False, context_tokens=16384)
    assert exp_off_channel.memory_graph_channel is False

    monkeypatch.delenv("LOCAL_MEMORY_GRAPH_CHANNEL", raising=False)
    monkeypatch.delenv("LOCAL_EXPERIMENTAL_PERSONAL_GRAPH", raising=False)
    env_default = Settings.from_env()
    assert env_default.experimental_personal_graph_enabled is False
    assert env_default.memory_graph_channel is False

    monkeypatch.setenv("LOCAL_EXPERIMENTAL_PERSONAL_GRAPH", "1")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "16384")
    env_exp = Settings.from_env()
    assert env_exp.experimental_personal_graph_enabled is True
    assert env_exp.memory_graph_channel is True

    monkeypatch.setenv("LOCAL_MEMORY_GRAPH_CHANNEL", "0")
    assert Settings.from_env().memory_graph_channel is False

    monkeypatch.setenv("LOCAL_EXPERIMENTAL_PERSONAL_GRAPH", "0")
    monkeypatch.setenv("LOCAL_MEMORY_GRAPH_CHANNEL", "1")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="teachcopilot"):
        forced_off = Settings.from_env()
    assert forced_off.experimental_personal_graph_enabled is False
    assert forced_off.memory_graph_channel is False
    assert any("memory_graph_channel" in rec.getMessage() or "LOCAL_MEMORY_GRAPH_CHANNEL" in rec.getMessage()
               for rec in caplog.records)


@pytest.mark.parametrize("route", ["study", "guided", "social"])
@pytest.mark.parametrize("role", ["student", "teacher"])
def test_chat_prompt_uses_actor_fast_memory_projection(route, role, monkeypatch):
    from local_app.rag import RagService
    from local_app.runtime import OllamaRuntime
    from tests.test_personal_memory_routing import LocalReplies

    monkeypatch.setattr("pipeline.learner_context.load_learner_context",
                        lambda *a, **k: SimpleNamespace(prompt_text="Профиль преподавателя"))
    settings = Settings(database_url="", context_tokens=16384)
    decision = {"in_scope": route == "study", "uses_prior_context": False,
                "search_query": "Дроби" if route == "study" else "", "social_turn": route == "social"}
    reply = {"study": '{"answer":"Начнём с примера.","citations":[]}',
             "guided": "Начнём с примера. [Этап: разминка]", "social": "Привет!"}[route]
    recording = LocalReplies(reply) if route == "guided" else LocalReplies(json.dumps(decision), reply)
    rag = RagService(None, OllamaRuntime(settings, session=recording), settings)
    rag.search = lambda *a, **k: [{"id": "material", "content": "Как сравнивать дроби."}]
    client, store, fake, teacher, student, _, _ = _make_t7_api(settings=settings, rag=rag)
    store.get_card(LEARNER)["interests"] = ["роботы"]
    headers = student if role == "student" else teacher
    session = client.post(f"/learners/{LEARNER}/learning-sessions", headers=headers,
                          json={"topic_id": "math"}).json()["learning_session_id"]
    if route == "guided":
        lesson = fake.save_lesson(LEARNER, "teacher-unified", topic_id="math", minutes=20,
                                  lesson_text=LESSON_TEXT, answers_text="ключ", validation={"ok": True},
                                  request_id="r", memory_revision=None)
        fake.confirm_lesson(LEARNER, "teacher-unified", lesson["lesson_id"], expected_revision=1, request_id="c")
        fake.attach_lesson(LEARNER, "teacher-unified", session, lesson["lesson_id"], request_id="a")
    response = client.post("/v1/chat/completions", headers=headers, json={
        "learner_id": LEARNER, "learning_session_id": session, "client_message_id": "fast-memory-test",
        "messages": [{"role": "user", "content": "Объясни дроби" if route == "study" else "Привет!"}],
        "metadata": {"lesson_mode": "guided"} if route == "guided" else {},
    })
    assert response.status_code == 200, response.text
    system = recording.requests[-1]["messages"][0]["content"]
    assert "космос" in system and "короткие примеры" in system
    assert "роботы" not in system
    assert ("Секретная заметка учителя про темп." in system) is (role == "teacher")
    if route in {"study", "social"}:
        assert ("ЦИТАТА В REF ИНТЕРЕСА" in system) is (role == "teacher")


def test_read_api_fast_memory_permissions_projection_and_disabled():
    client, store, fake, teacher, student, other_teacher, other_student = _make_t7_api()
    student_session = client.post(
        f"/learners/{LEARNER}/learning-sessions", headers=student, json={"topic_id": "math"}
    ).json()["learning_session_id"]
    teacher_session = client.post(
        f"/learners/{LEARNER}/learning-sessions", headers=teacher, json={"topic_id": "math"}
    ).json()["learning_session_id"]

    # Assigned teacher sees the full fast_memory projection.
    t_resp = client.get(f"/learners/{LEARNER}/fast-memory", headers=teacher,
                        params={"learning_session_id": student_session})
    assert t_resp.status_code == 200, t_resp.text
    t_data = t_resp.json()
    assert t_data["method"] == "unified_fast_memory"
    assert t_data["learning"]["confirmed_observations"][0]["notes"] == "Секретная заметка учителя про темп."
    assert t_data["learning"]["errors"] and t_data["learning"]["help"]
    assert "СЕКРЕТНАЯ ЦИТАТА ИНТЕРЕСА" in json.dumps(t_data, ensure_ascii=False)
    assert "ЦИТАТА ОШИБКИ УЧЕНИКА" in json.dumps(t_data, ensure_ascii=False)

    # Linked student sees own fast_memory without teacher-only fields and with source_refs texts redacted.
    s_resp = client.get(f"/learners/{LEARNER}/fast-memory", headers=student,
                        params={"learning_session_id": student_session})
    assert s_resp.status_code == 200, s_resp.text
    s_data = s_resp.json()
    assert s_data["method"] == "unified_fast_memory"
    assert s_data["learner_id"] == LEARNER
    assert s_data["personal"]["interests"][0]["value"] == "космос"
    assert s_data["personal"]["avoided_interests"][0]["value"] == "страшные истории"
    assert s_data["personal"]["preferences"][0]["value"] == "короткие примеры"
    assert len(s_data["learning"]["goals"]) == 2
    assert s_data["learning"]["unfinished"]["lesson_id"] == "lesson-1"
    for forbidden_section in ("confirmed_observations", "errors", "help"):
        assert forbidden_section not in s_data["learning"]
    dumped = json.dumps(s_data, ensure_ascii=False)
    for leaked in (
        "СЕКРЕТНАЯ ЦИТАТА ИНТЕРЕСА",
        "ЦИТАТА В REF ИНТЕРЕСА",
        "ЦИТАТА В CONFIRM",
        "ЦИТАТА ИЗ ДИАЛОГА ЦЕЛИ",
        "Секретная заметка учителя про темп.",
        "ЦИТАТА НАБЛЮДЕНИЯ",
        "ЦИТАТА ОШИБКИ УЧЕНИКА",
        "СКРЫТЫЙ ТЕКСТ",
        "digit_swap",
        "разбор по разрядам",
    ):
        assert leaked not in dumped
    assert "evidence" not in s_data["personal"]["interests"][0]

    # Student cannot read a teacher-owned session via learning_session_id; other teacher/student get 403.
    assert client.get(f"/learners/{LEARNER}/fast-memory", headers=student,
                      params={"learning_session_id": teacher_session}).status_code == 403
    assert client.get(f"/learners/{LEARNER}/fast-memory", headers=other_teacher).status_code == 403
    assert client.get(f"/learners/{LEARNER}/fast-memory", headers=other_student).status_code == 403
    assert client.get(f"/learners/{LEARNER}/fast-memory").status_code == 401

    # Disabled memory -> 503 for authorized teacher and student, still 403 for unassigned teacher.
    off_client, _, _, off_teacher, off_student, off_other_teacher, _ = _make_t7_api(
        settings=Settings(database_url="", personal_memory_enabled=False)
    )
    assert off_client.get(f"/learners/{LEARNER}/fast-memory", headers=off_teacher).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/fast-memory", headers=off_student).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/fast-memory", headers=off_other_teacher).status_code == 403


def test_read_api_previous_lesson_permissions_and_disabled():
    client, _, fake, teacher, student, other_teacher, other_student = _make_t7_api()
    resp = client.get(f"/learners/{LEARNER}/previous-lesson", headers=teacher)
    assert resp.status_code == 200, resp.text
    assert resp.json() == fake.previous_lesson

    fake.previous_lesson = None
    empty = client.get(f"/learners/{LEARNER}/previous-lesson", headers=teacher)
    assert empty.status_code == 200 and empty.json() is None

    assert client.get(f"/learners/{LEARNER}/previous-lesson", headers=student).status_code == 403
    assert client.get(f"/learners/{LEARNER}/previous-lesson", headers=other_teacher).status_code == 403
    assert client.get(f"/learners/{LEARNER}/previous-lesson", headers=other_student).status_code == 403
    assert client.get(f"/learners/{LEARNER}/previous-lesson").status_code == 401

    off_client, _, _, off_teacher, off_student, off_other_teacher, _ = _make_t7_api(
        settings=Settings(database_url="", personal_memory_enabled=False)
    )
    assert off_client.get(f"/learners/{LEARNER}/previous-lesson", headers=off_teacher).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/previous-lesson", headers=off_student).status_code == 403
    assert off_client.get(f"/learners/{LEARNER}/previous-lesson", headers=off_other_teacher).status_code == 403


def test_read_api_recall_budget_permissions_and_disabled():
    client, _, fake, teacher, student, other_teacher, other_student = _make_t7_api(context_tokens=16384)
    resp = client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher, params={"q": "аквариумы"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["student_account_id"] == "student-unified"
    assert body["text"] == "Ученик: Я люблю задачи про аквариумы."
    assert body["source_ids"] == ["src-1"]
    assert body["context_documents"][0]["lesson_id"] == "lesson-1"
    assert body["diagnostics"]["budget_bytes"] == 12000
    assert body["budget"] == {"requested": None, "applied": 12000}
    assert fake.recall_calls[-1] == ("preview", LEARNER, "teacher-unified", None, "аквариумы", 12000)

    smaller = client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher,
                         params={"q": "аквариумы", "budget": 2500, "student_account_id": "student-unified"})
    assert smaller.status_code == 200
    assert smaller.json()["budget"] == {"requested": 2500, "applied": 2500}
    assert smaller.json()["diagnostics"]["budget_bytes"] == 2500
    assert fake.recall_calls[-1] == (
        "preview", LEARNER, "teacher-unified", "student-unified", "аквариумы", 2500,
    )

    oversized = client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher,
                           params={"q": "аквариумы", "budget": 50000})
    assert oversized.status_code == 200
    assert oversized.json()["budget"] == {"requested": 50000, "applied": 12000}
    assert oversized.json()["diagnostics"]["budget_bytes"] == 12000

    assert client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher, params={"q": "   "}).status_code == 422
    assert client.get(f"/learners/{LEARNER}/memory/recall", headers=teacher,
                      params={"q": "аквариумы", "budget": 0}).status_code == 422
    assert client.get(f"/learners/{LEARNER}/memory/recall", headers=student,
                      params={"q": "аквариумы"}).status_code == 403
    assert client.get(f"/learners/{LEARNER}/memory/recall", headers=other_teacher,
                      params={"q": "аквариумы"}).status_code == 403
    assert client.get(f"/learners/{LEARNER}/memory/recall", headers=other_student,
                      params={"q": "аквариумы"}).status_code == 403
    assert client.get(f"/learners/{LEARNER}/memory/recall", params={"q": "аквариумы"}).status_code == 401

    off_client, _, _, off_teacher, off_student, off_other_teacher, _ = _make_t7_api(
        settings=Settings(database_url="", personal_memory_enabled=False)
    )
    assert off_client.get(f"/learners/{LEARNER}/memory/recall", headers=off_teacher,
                          params={"q": "аквариумы"}).status_code == 503
    assert off_client.get(f"/learners/{LEARNER}/memory/recall", headers=off_student,
                          params={"q": "аквариумы"}).status_code == 403
    assert off_client.get(f"/learners/{LEARNER}/memory/recall", headers=off_other_teacher,
                          params={"q": "аквариумы"}).status_code == 403


def test_unified_memory_recall_preview_runs_for_linked_student_with_student_audience(monkeypatch):
    import local_app.unified_memory as unified_memory_mod

    class PreviewStore:
        def get_account(self, account_id):
            roles = {"teacher-1": "teacher", "student-1": "student", "other-teacher": "teacher"}
            return {"id": account_id, "role": roles[account_id]}

        def authorize_learner_access(self, actor_id, learner_id):
            return actor_id in ("teacher-1", "student-1") and learner_id == LEARNER

        def list_learner_student_account_ids(self, learner_id):
            assert learner_id == LEARNER
            return ["student-1"]

    calls = []

    def fake_recall_own(store, runtime, learner_id, actor_id, query, **kwargs):
        calls.append((learner_id, actor_id, query, kwargs["student_audience"], kwargs["budget_bytes"]))
        return {"text": "пицца"}

    monkeypatch.setattr(unified_memory_mod, "recall_own_conversation", fake_recall_own)
    service = UnifiedMemoryService(PreviewStore(), runtime=None)

    for unauthorized in ("student-1", "other-teacher"):
        with pytest.raises(PermissionError):
            service.recall_preview(LEARNER, unauthorized, "student-1", "пицца", 3000)
    result = service.recall_preview(LEARNER, "teacher-1", None, "пицца", 3000)
    assert result == {"text": "пицца", "student_account_id": "student-1"}
    assert calls == [(LEARNER, "student-1", "пицца", True, 3000)]
