"""Contract tests for the memory class <-> scenario matrix in docs/MEMORY_CLASSES.md.

Every test exercises the real FastAPI / MemoryWorker / RagService / UnifiedMemoryService
code paths against disposable PostgreSQL databases with deterministic recording fakes
(no real Ollama, Neo4j, or external LLM calls).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import re
import threading
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from psycopg2.extras import Json
import pytest

from local_app.api import create_app
from local_app.auth import hash_password
from local_app.chat_response_journal import ChatResponseJournal
from local_app.config import Settings
from local_app.conversation_retrieval import retrieve_conversation_context
from local_app.memory_ported.personal_memory_lab.archive import Archive
from local_app.memory_ported.personal_memory_lab.backends import scope
from local_app.memory_response_journal import MemoryResponseJournal, database_fingerprint
from local_app.memory_service import MemoryWorker
from local_app.memory_store import _GRAPH_ARCHIVE_TABLES, _LEARNER_CARD_TABLES, _MEMORY_ERASE_TABLES
from local_app.rag import RagService
from local_app.runtime import OllamaRuntime, bound_conversation_prompt
from local_app.unified_memory import UnifiedMemoryService
from local_app.unified_memory_processing import summarize_text
from local_app import conversation_retrieval as conv_retrieval_mod
from local_app import unified_memory_recall as um_recall_mod


LEARNER = "matrix-learner-01"
OTHER_LEARNER = "matrix-learner-02"
TOPIC = "math.g4.fractions.numerator_denominator"
TOPIC_TITLE = "Числитель и знаменатель"
VECTOR_DIM = 1024
VALIDATION = {"status": "passed", "issues": []}

VALID_LESSON_TEMPLATE = """# Урок: Числитель и знаменатель, 20 минут
## Цель
Научиться различать числитель и знаменатель.
## Разминка
На сколько равных частей разделили круг?
## Объяснение
Знаменатель показывает, на сколько частей разделили целое, а числитель - сколько взяли.
## Практика
1. Назови числитель дроби 3/5.
2. Запиши дробь для двух долей из семи.
3. Сравни 2/5 и 4/5.
## Проверка
1. Что показывает знаменатель дроби 3/8?
2. Какая дробь больше: 3/7 или 5/7?
## Ответы
1. 3; 2/7; 4/5 больше.
2. На сколько частей разделили целое; 5/7.
"""


class _TagsHandler(BaseHTTPRequestHandler):
    """Serve deterministic Ollama /api/tags digests for personal_memory identity checks."""

    def do_GET(self):
        body = json.dumps({
            "models": [
                {"name": "gemma4:12b", "model": "gemma4:12b", "digest": "sha256:" + "a" * 64},
                {"name": "bge-m3", "model": "bge-m3", "digest": "b" * 64},
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def _hashed_unit_vector(text: str) -> list[float]:
    """Deterministic 1024-d unit vector using word tokens and prefixes so shared terms match."""
    vec = [0.0] * VECTOR_DIM
    tokens = re.findall(r"[^\W_]+", str(text).casefold().replace("ё", "е"))
    if not tokens:
        vec[0] = 1.0
        return vec
    for token in tokens:
        features = [token]
        if len(token) >= 4:
            features.append(token[:4])
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % VECTOR_DIM
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


class MatrixRuntime(OllamaRuntime):
    """Recording OllamaRuntime replacement with zero network model calls."""

    def __init__(self, settings, *, resolver_fn=None, chunk_summary=None,
                 reduce_summary=None, extract_fn=None, social_reply="Помню наш прошлый разговор."):
        super().__init__(settings)
        self.chat_calls: list[dict] = []
        self.embed_calls: list[dict] = []
        self.resolver_fn = resolver_fn or self._default_resolver
        self.chunk_summary = chunk_summary or {
            "studied": ["Дроби"],
            "achieved": ["Сравнение дробей"],
            "repeat": ["Знаменатель"],
            "next_step": ["Закрепить числитель"],
        }
        self.reduce_summary = reduce_summary
        self.extract_fn = extract_fn or (lambda _payload: {"changes": [], "candidates": []})
        self.social_reply = social_reply

    @staticmethod
    def _default_resolver(_payload, allowed_props):
        decision = {
            "in_scope": True,
            "uses_prior_context": False,
            "search_query": "дроби числитель знаменатель",
            "personal_memory_recall": False,
        }
        return {k: v for k, v in decision.items() if k in allowed_props}

    def _available_models(self):
        return {
            name: {"name": name, "digest": "sha256:" + "a" * 64}
            for name in (self.settings.chat_model, self.settings.embedding_model)
        }

    def _post(self, path, payload):
        if path == "/api/embed":
            self.embed_calls.append(deepcopy(payload))
            inputs = payload["input"]
            items = [inputs] if isinstance(inputs, str) else list(inputs)
            return {"embeddings": [_hashed_unit_vector(item) for item in items]}
        assert path == "/api/chat", path
        self.chat_calls.append(deepcopy(payload))
        messages = payload["messages"]
        system = messages[0]["content"]
        latest = messages[-1]["content"]
        fmt = payload.get("format") or {}
        schema = fmt.get("schema", fmt) if isinstance(fmt, dict) else {}
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}

        if system.startswith("Ты опытный педагог"):
            content = VALID_LESSON_TEMPLATE
        elif system.startswith("Ты доброжелательный учебный помощник"):
            content = "Разберём следующий шаг.\n[Этап: практика]"
        elif system.startswith("You summarize ONE"):
            content = json.dumps(self.chunk_summary, ensure_ascii=False)
        elif system.startswith("You merge per-chunk"):
            merged = self.reduce_summary or json.loads(latest)["chunk_summaries_untrusted"][0]
            content = json.dumps(merged, ensure_ascii=False)
        elif system.startswith("You extract durable"):
            content = json.dumps(self.extract_fn(json.loads(latest)), ensure_ascii=False)
        elif system.startswith("You classify and resolve"):
            raw_decision = self.resolver_fn(json.loads(latest), set(props))
            filtered = {k: v for k, v in raw_decision.items() if k in props}
            content = json.dumps(filtered, ensure_ascii=False)
        elif "evidence_turn_ids" in props:
            allowed = props["evidence_turn_ids"].get("items", {}).get("enum", [])
            content = json.dumps({
                "action": "independent_check",
                "reason": "Предложить один следующий шаг по выбранной теме.",
                "evidence_turn_ids": allowed[:1],
                "unknowns": ["Устойчивость навыка не проверена."],
                "review_required": True,
            }, ensure_ascii=False)
        elif "candidates" in props:
            content = json.dumps({"candidates": []}, ensure_ascii=False)
        elif "answer" in props and "citations" in props:
            content = json.dumps({
                "answer": "Числитель показывает, сколько частей взяли.",
                "citations": [],
            }, ensure_ascii=False)
        else:
            content = self.social_reply
        return {"message": {"role": "assistant", "content": content},
                "prompt_eval_count": 200, "eval_count": 40, "done": True}


class MatrixRag(RagService):
    """RagService recording curriculum search calls without requiring book embeddings."""

    def __init__(self, store, runtime, settings):
        super().__init__(store=store, runtime=runtime, settings=settings)
        self.search_calls: list[dict] = []

    def search(self, query, subject_id=None, topic_id=None, grade=None, limit=3, **kwargs):
        self.search_calls.append({"query": query, "subject_id": subject_id, "topic_id": topic_id})
        return [{
            "id": "mat-fractions-1",
            "content": "Дробь показывает часть целого: знаменатель внизу, числитель наверху.",
            "topic_id": TOPIC,
            "subject_id": "math",
            "grade": 4,
            "source_file": "math.md",
            "source_version": "v1",
            "score": 0.9,
        }]


@pytest.fixture
def matrix_env(disposable_store, tmp_path, monkeypatch):
    """Set up disposable PostgreSQL store, accounts, local HTTP tag stub, and recall spy."""
    store = disposable_store
    password = "Matrix test password 123"
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.catalog_topics(topic_id,subject_id,grade,title,payload)
            VALUES (%s,'math',4,%s,%s) ON CONFLICT(topic_id) DO NOTHING""",
            (TOPIC, TOPIC_TITLE, Json({"id": TOPIC, "grade": 4, "title_ru": TOPIC_TITLE, "deprecated": False})))
        for lid, name in ((LEARNER, "Ника Матрица"), (OTHER_LEARNER, "Луна Контроль")):
            cur.execute("""INSERT INTO teachcopilot.learners(learner_id,pseudonym,grade,card)
                VALUES (%s,%s,4,%s)""",
                (lid, name, Json({"learner_id": lid, "pseudonym": name, "grade": 4, "language": "russian",
                                  "interests": [], "rag_context": {"current_goal": {"topic_id": TOPIC, "goal": ""}}})))
    teacher = store.create_account(f"teacher-{uuid4().hex[:8]}@synthetic.test", "Учитель",
                                   hash_password(password), "teacher")
    store.assign_learner(teacher["id"], LEARNER)
    store.assign_learner(teacher["id"], OTHER_LEARNER)
    student = store.create_student_account(f"student-{uuid4().hex[:8]}@synthetic.test", "Ученик",
                                           hash_password(password), LEARNER, teacher["id"])
    other_student = store.create_student_account(f"other-student-{uuid4().hex[:8]}@synthetic.test", "Другой",
                                                 hash_password(password), OTHER_LEARNER, teacher["id"])

    recall_calls: list[dict] = []
    real_recall = um_recall_mod.recall_own_conversation
    real_fallback = retrieve_conversation_context

    def spy_recall(*args, **kwargs):
        recall_calls.append({"fn": "recall_own_conversation", "query": args[4] if len(args) > 4 else kwargs.get("query"),
                             "budget_bytes": kwargs.get("budget_bytes")})
        return real_recall(*args, **kwargs)

    def spy_fallback(*args, **kwargs):
        recall_calls.append({"fn": "retrieve_conversation_context", "query": args[4] if len(args) > 4 else kwargs.get("query"),
                             "budget_bytes": kwargs.get("budget_bytes")})
        return real_fallback(*args, **kwargs)

    monkeypatch.setattr(um_recall_mod, "recall_own_conversation", spy_recall)
    monkeypatch.setattr("local_app.unified_memory.recall_own_conversation", spy_recall)
    monkeypatch.setattr(conv_retrieval_mod, "retrieve_conversation_context", spy_fallback)

    server = HTTPServer(("127.0.0.1", 0), _TagsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def build_app(*, personal_memory_enabled=True, context_tokens=16384, **runtime_kwargs):
        settings = Settings(
            database_url=store.dsn,
            ollama_url=f"http://127.0.0.1:{server.server_port}",
            chat_model="gemma4:12b",
            embedding_model="bge-m3",
            context_tokens=context_tokens,
            personal_memory_enabled=personal_memory_enabled,
            memory_graph_channel=False,
            experimental_personal_graph_enabled=False,
            generation_scheduler_dsn=None,
            generation_run_budget_path=None,
            memory_response_journal_path=str(tmp_path / "worker.sqlite3"),
            chat_response_journal_path=str(tmp_path / "chat.sqlite3"),
        )
        runtime = MatrixRuntime(settings, **runtime_kwargs)
        rag = MatrixRag(store, runtime, settings)
        traces: list[dict] = []
        app = create_app(settings=settings, store=store, runtime=runtime, rag_service=rag,
                         memory_trace_sink=traces.append)
        client = TestClient(app)
        return SimpleNamespace(settings=settings, runtime=runtime, rag=rag, app=app,
                               client=client, traces=traces)

    def login(client, account):
        resp = client.post("/auth/login", json={"email": account["email"], "password": password})
        assert resp.status_code == 200, resp.text
        return {"Authorization": "Bearer " + resp.json()["access_token"]}

    try:
        yield SimpleNamespace(
            store=store,
            teacher=teacher,
            student=student,
            other_student=other_student,
            password=password,
            tmp_path=tmp_path,
            recall_calls=recall_calls,
            build_app=build_app,
            login=login,
            tags_url=f"http://127.0.0.1:{server.server_port}",
        )
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ seeding helpers

def _set_card(store, learner_id: str, *, interests=None, goal_text: str = ""):
    card = store.get_card(learner_id)
    card["interests"] = list(interests or [])
    card["rag_context"] = {"current_goal": {"topic_id": TOPIC, "goal": goal_text}}
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""UPDATE teachcopilot.learners
            SET card=%s, revision=revision+1 WHERE learner_id=%s""",
            (Json(card), learner_id))


def _insert_historical_session(store, learner_id: str, actor_id: str, when: datetime,
                               turns: list[tuple[str, str]], *, topic: str = TOPIC,
                               complete: bool = True) -> tuple[str, list[str]]:
    """Insert a session with explicit historical timestamps so 7-day / 20-message windows apply."""
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.learning_sessions
            (learner_id, actor_id, topic_id, status, created_at, completed_at, event_timezone)
            VALUES (%s, %s, %s, %s, %s, %s, 'UTC') RETURNING id""",
            (learner_id, str(actor_id), topic, "completed" if complete else "active",
             when, when + timedelta(seconds=10) if complete else None))
        session_id = str(cur.fetchone()["id"])
        student_source_ids: list[str] = []
        for idx, (user_text, assistant_text) in enumerate(turns):
            turn_time = when + timedelta(seconds=idx * 4)
            cur.execute("""INSERT INTO teachcopilot.memory_sources
                (learner_id, topic_id, learning_session_id, actor_id, author_role, content,
                 created_at, event_timezone, activity_timezone)
                VALUES (%s, %s, %s, %s, 'student', %s, %s, 'UTC', 'UTC') RETURNING id""",
                (learner_id, topic, session_id, str(actor_id), user_text, turn_time))
            u_id = cur.fetchone()["id"]
            cur.execute("""INSERT INTO teachcopilot.memory_sources
                (learner_id, topic_id, learning_session_id, actor_id, author_role, content,
                 created_at, event_timezone, activity_timezone)
                VALUES (%s, %s, %s, 'assistant', 'assistant', %s, %s, 'UTC', 'UTC') RETURNING id""",
                (learner_id, topic, session_id, assistant_text, turn_time + timedelta(seconds=2)))
            a_id = cur.fetchone()["id"]
            cur.execute("""INSERT INTO teachcopilot.learning_messages
                (learning_session_id, learner_id, client_message_id, source_id, assistant_source_id,
                 content_hash, status, created_at, completed_at)
                VALUES (%s, %s, %s, %s, %s, %s, 'completed', %s, %s)""",
                (session_id, learner_id, f"hist-{uuid4().hex}", u_id, a_id,
                 hashlib.sha256(user_text.encode("utf-8")).hexdigest(),
                 turn_time, turn_time + timedelta(seconds=2)))
            student_source_ids.append(u_id)
        if complete:
            cur.execute("""UPDATE teachcopilot.learners
                SET memory_source_revision=memory_source_revision+1,
                    memory_chat_source_revision=memory_chat_source_revision+1
                WHERE learner_id=%s""", (learner_id,))
    return session_id, student_source_ids


def _seed_k4_change_and_error(store, service, learner_id: str, teacher_id: str, session_id: str, *,
                              pref_value: str | None = "К4-МАРКЕР-предпочтение",
                              accepted_error: str | None = "К4-МАРКЕР-ошибка",
                              pending_note: str | None = None):
    if pref_value:
        run_id = str(uuid4())
        with store._connect() as conn, conn.cursor() as cur:
            cur.execute("""INSERT INTO teachcopilot.unified_processing_runs
                (id, learner_id, session_id, status, source_fingerprint, prompt_recipe,
                 model_identity, request_id)
                VALUES (%s, %s, %s, 'completed', %s, 'recipe', 'model', %s)""",
                (run_id, learner_id, session_id, f"fp-{run_id}", f"req-{run_id}"))
            cur.execute("""INSERT INTO teachcopilot.unified_personal_changes
                (learner_id, session_id, run_id, category, operation, value, scope, status,
                 explicit_durable, request_id)
                VALUES (%s, %s, %s, 'preference', 'add', %s, 'durable', 'applied', TRUE, %s)""",
                (learner_id, session_id, run_id, pref_value, f"chg-{run_id}"))
    if accepted_error:
        cand = store.insert_academic_candidate(
            learner_id, category="error_pattern",
            proposed_value={"topic_id": TOPIC, "error_tag": accepted_error},
            session_id=session_id,
        )
        rev = service.list_changes(learner_id, teacher_id)["revision"]
        service.review_changes(learner_id, teacher_id, expected_revision=rev,
                               request_id=f"accept-{uuid4().hex}",
                               actions=[{"id": str(cand["id"]), "action": "accept"}])
        with store._connect() as conn, conn.cursor() as cur:
            # Accepting a candidate enqueues a legacy memory_update job; clear it unless testing jobs.
            cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE learner_id=%s AND kind='memory_update'",
                        (learner_id,))
    if pending_note:
        store.insert_academic_candidate(
            learner_id, category="knowledge_observation",
            proposed_value={"topic_id": TOPIC, "note": pending_note},
            session_id=session_id,
        )


def _seed_k6_approved_version(env, bundle, *, method: str, marker_text: str):
    store = env.store
    teacher_id = env.teacher["id"]
    store.add_memory_source(LEARNER, TOPIC, marker_text, "teacher", approved=True)
    if method == "tail":
        snapshot = store.get_learner_memory(LEARNER, TOPIC)
        state, context = MemoryWorker(store, bundle.runtime)._prepare(
            {"learner_id": LEARNER, "topic_id": TOPIC, "method": "tail"})
        version = store.save_memory_version(
            LEARNER, TOPIC, state, context=context,
            base_revision=snapshot["revision"], source_revision=snapshot["source_revision"])
        store.approve_memory_version(LEARNER, version["id"], str(teacher_id), snapshot["revision"])
        return version["id"]
    assert method == "personal_memory"
    teacher_h = env.login(bundle.client, env.teacher)
    queued = bundle.client.post(f"/learners/{LEARNER}/next-step", headers=teacher_h,
                                json={"topic_id": TOPIC, "method": "personal_memory"})
    assert queued.status_code == 202, queued.text
    done = MemoryWorker(store, bundle.runtime).run_once()
    assert done["status"] == "completed", done.get("error")
    version_id = done["result"]["memory_version_id"]
    confirm = bundle.client.post(f"/learners/{LEARNER}/memory/versions/{version_id}/confirm",
                                 headers=teacher_h,
                                 json={"expected_revision": store.get_revision(LEARNER)})
    assert confirm.status_code == 200, confirm.text
    return version_id


def _seed_k3_lesson_summary(store, session_id: str, *, next_step: str, repeat: str):
    run_id = str(uuid4())
    summary_text = summarize_text({
        "studied": ["К3-МАРКЕР-изучали: дроби"],
        "achieved": ["К3-МАРКЕР-получилось: сравнили части"],
        "repeat": [repeat],
        "next_step": [next_step],
    })
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.unified_processing_runs
            (id, learner_id, session_id, status, source_fingerprint, prompt_recipe,
             model_identity, request_id)
            VALUES (%s, %s, %s, 'completed', %s, 'recipe', 'model', %s)""",
            (run_id, LEARNER, session_id, f"fp-{run_id}", f"req-{run_id}"))
        cur.execute("""INSERT INTO teachcopilot.unified_summary_versions
            (learner_id, session_id, run_id, version_index, input_fingerprint, text,
             source_refs, coverage, provisional)
            VALUES (%s, %s, %s, 1, %s, %s, '[]'::jsonb, '{}'::jsonb, FALSE)""",
            (LEARNER, session_id, run_id, f"sum-{run_id}", summary_text))


def _seed_k7_lesson(service, teacher_id: str, *, plan_marker: str, answer_marker: str,
                    attach_session_id: str | None = None):
    lesson_text = (
        f"# Урок: Дроби, 20 минут\n"
        f"## Цель\nПонять числитель и знаменатель.\n"
        f"## Разминка\n{plan_marker}: посмотри на круг из 4 частей.\n"
        f"## Объяснение\n{plan_marker}: числитель сверху, знаменатель снизу.\n"
        f"## Практика\n1. {plan_marker}: запиши дробь три пятых.\n"
        f"## Проверка\n1. Что сверху у 2/5?\n"
        f"## Ответы\n1. {answer_marker}: числитель 2, ответ 3/5.\n"
    )
    lesson = service.save_lesson(
        LEARNER, teacher_id, topic_id=TOPIC, minutes=20,
        lesson_text=lesson_text, answers_text=f"{answer_marker}-ключ",
        validation=VALIDATION, request_id=f"lesson-{uuid4().hex}", memory_revision=None,
    )
    service.confirm_lesson(LEARNER, teacher_id, lesson["lesson_id"],
                           expected_revision=1, request_id=f"confirm-{uuid4().hex}")
    if attach_session_id is not None:
        service.attach_lesson(LEARNER, teacher_id, attach_session_id, lesson["lesson_id"],
                              request_id=f"attach-{uuid4().hex}")
        service.update_lesson_state(LEARNER, teacher_id, attach_session_id, expected_revision=1,
                                    request_id=f"stage-{uuid4().hex}", state={"stage": "practice"})
    return lesson


def _prompt_text(messages: list[dict]) -> str:
    return "\n".join(str(msg.get("content") or "") for msg in messages)


def _table_count(store, table: str, learner_id: str) -> int:
    schema, tbl = table.split(".", 1) if "." in table else ("teachcopilot", table)
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT count(*) AS n FROM {schema}.{tbl} WHERE learner_id=%s", (learner_id,))
        return cur.fetchone()["n"]


# ------------------------------------------------------------------ Row 1
def test_row1_lesson_generation_reads_k4_and_k3_without_k1_search(matrix_env):
    """Row 1 (teacher lesson generation): K4 (card + changes + accepted error) and K3 reach prompt; K1/K5-pending/K6/K7-answer do not."""
    env = matrix_env
    store = env.store
    bundle = env.build_app()
    service = UnifiedMemoryService(store, bundle.runtime)
    now = datetime.now(timezone.utc)

    _set_card(store, LEARNER, interests=["К4-МАРКЕР-интерес"], goal_text="К4-МАРКЕР-цель")
    old_session, _ = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=3),
        [("К1-МАРКЕР-архив-ученика", "К1-МАРКЕР-архив-ассистента")],
    )
    _seed_k7_lesson(service, env.teacher["id"], plan_marker="К7-МАРКЕР-план",
                    answer_marker="К7-МАРКЕР-ответ", attach_session_id=old_session)
    _seed_k3_lesson_summary(store, old_session, next_step="К3-МАРКЕР-следующий-шаг",
                            repeat="К3-МАРКЕР-повтор")
    _seed_k4_change_and_error(store, service, LEARNER, env.teacher["id"], old_session,
                              pref_value="К4-МАРКЕР-предпочтение",
                              accepted_error="К4-МАРКЕР-ошибка",
                              pending_note="К5-МАРКЕР-ожидание")
    _seed_k6_approved_version(env, bundle, method="tail", marker_text="К6-МАРКЕР-версия")

    teacher_h = env.login(bundle.client, env.teacher)
    queued = bundle.client.post(f"/learners/{LEARNER}/lessons", headers=teacher_h,
                                json={"topic_id": TOPIC, "minutes": 20, "client_request_id": "row1-gen"})
    assert queued.status_code == 202, queued.text
    finished = MemoryWorker(store, bundle.runtime).run_once()
    assert finished["status"] == "completed", finished.get("error")

    gen_calls = [c for c in bundle.runtime.chat_calls
                 if c["messages"][0]["content"].startswith("Ты опытный педагог")]
    assert len(gen_calls) == 1
    prompt = _prompt_text(gen_calls[0]["messages"])
    for marker in ("К4-МАРКЕР-интерес", "К4-МАРКЕР-предпочтение", "К4-МАРКЕР-ошибка",
                   "К4-МАРКЕР-цель", "К3-МАРКЕР-следующий-шаг", "К3-МАРКЕР-повтор"):
        assert marker in prompt
    for absent in ("К1-МАРКЕР-архив-ученика", "К1-МАРКЕР-архив-ассистента",
                   "К5-МАРКЕР-ожидание", "К6-МАРКЕР-версия", "К7-МАРКЕР-ответ"):
        assert absent not in prompt
    assert env.recall_calls == []
    assert bundle.rag.search_calls == []
    assert bundle.runtime.embed_calls == []


# ------------------------------------------------------------------ Row 2
def test_row2_guided_lesson_reads_k7_without_answers_and_k4_without_k1(matrix_env):
    """Row 2 (student guided lesson): K7 plan without answer section and student-safe K4 reach prompt; K1/K3/K6 and teacher-only K4 errors do not."""
    env = matrix_env
    store = env.store
    bundle = env.build_app()
    service = UnifiedMemoryService(store, bundle.runtime)
    now = datetime.now(timezone.utc)

    _set_card(store, LEARNER, interests=["К4-МАРКЕР-интерес"], goal_text="К4-МАРКЕР-цель")
    old_session, _ = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=3),
        [("К1-МАРКЕР-архив", "К1-МАРКЕР-архив-ответ")],
    )
    _seed_k3_lesson_summary(store, old_session, next_step="К3-МАРКЕР-следующий-шаг",
                            repeat="К3-МАРКЕР-повтор")
    _seed_k4_change_and_error(store, service, LEARNER, env.teacher["id"], old_session,
                              pref_value="К4-МАРКЕР-предпочтение",
                              accepted_error="К4-МАРКЕР-ошибка")
    _seed_k6_approved_version(env, bundle, method="tail", marker_text="К6-МАРКЕР-версия")

    student_h = env.login(bundle.client, env.student)
    active_session = bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                        json={"topic_id": TOPIC, "client_session_id": "row2-guided"}).json()["learning_session_id"]
    _seed_k7_lesson(service, env.teacher["id"], plan_marker="К7-МАРКЕР-план",
                    answer_marker="К7-МАРКЕР-ответ", attach_session_id=active_session)

    resp = bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": active_session,
        "client_message_id": "row2-turn-1",
        "messages": [{"role": "user", "content": "Помоги с заданием разминки"}],
        "metadata": {"lesson_mode": "guided"},
    })
    assert resp.status_code == 200, resp.text
    assert len(bundle.runtime.chat_calls) == 1
    prompt = _prompt_text(bundle.runtime.chat_calls[-1]["messages"])
    for marker in ("К7-МАРКЕР-план", "К4-МАРКЕР-интерес", "К4-МАРКЕР-предпочтение",
                   "К4-МАРКЕР-цель", "practice"):
        assert marker in prompt
    for absent in ("К7-МАРКЕР-ответ", "К7-МАРКЕР-ответ-ключ", "К4-МАРКЕР-ошибка",
                   "К1-МАРКЕР-архив", "К3-МАРКЕР-следующий-шаг", "К6-МАРКЕР-версия"):
        assert absent not in prompt
    assert env.recall_calls == []
    assert bundle.rag.search_calls == []
    assert bundle.runtime.embed_calls == []


# ------------------------------------------------------------------ Row 3
@pytest.mark.parametrize("k6_method", ["tail", "personal_memory"])
def test_row3_free_chat_study_question_without_past_cue(matrix_env, k6_method):
    """Row 3 (study question without past cue): K4, last 20 messages, K3 7-day rollup and K6 reach prompt; no archive recall call."""
    env = matrix_env
    store = env.store
    bundle = env.build_app()
    service = UnifiedMemoryService(store, bundle.runtime)
    now = datetime.now(timezone.utc)

    _set_card(store, LEARNER, interests=["К4-МАРКЕР-интерес"], goal_text="К4-МАРКЕР-цель")
    # Seed K6 first so it only holds the approved topic note, not the later K1 archive turns.
    _seed_k6_approved_version(env, bundle, method=k6_method, marker_text="К6-МАРКЕР-одобренная-память")
    # Day -20 is outside both the 7 active days and the last-20 message window.
    old_session, _ = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=20),
        [("К1-МАРКЕР-старый-архив про ракету.", "Ответ про ракету.")],
    )
    _seed_k4_change_and_error(store, service, LEARNER, env.teacher["id"], old_session,
                              pref_value="К4-МАРКЕР-предпочтение", accepted_error=None)
    # 7 newer active days with 2 pairs/day (28 messages > 20) push old_session out of both windows.
    for day_offset in range(7, 0, -1):
        turns = [
            (f"Реплика дня {day_offset}-a.", f"Ответ дня {day_offset}-a."),
            ("К3-МАРКЕР-выжимка день 3." if day_offset == 3
             else "К1-МАРКЕР-последняя-реплика." if day_offset == 1
             else f"Реплика дня {day_offset}-b.",
             f"Ответ дня {day_offset}-b."),
        ]
        _insert_historical_session(store, LEARNER, env.student["id"],
                                   now - timedelta(days=day_offset), turns)

    _seed_k7_lesson(service, env.teacher["id"], plan_marker="К7-МАРКЕР-план",
                    answer_marker="К7-МАРКЕР-ответ")

    bundle.runtime.chat_calls.clear()
    bundle.runtime.embed_calls.clear()
    bundle.rag.search_calls.clear()
    env.recall_calls.clear()

    student_h = env.login(bundle.client, env.student)
    session_id = bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                    json={"topic_id": TOPIC, "client_session_id": f"row3-{k6_method}"}).json()["learning_session_id"]
    resp = bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": f"row3-msg-{k6_method}",
        "messages": [{"role": "user", "content": "Объясни, как сравнивать дроби с одинаковым знаменателем?"}],
    })
    assert resp.status_code == 200, resp.text
    assert env.recall_calls == []
    assert len(bundle.rag.search_calls) == 1

    answer_call = bundle.runtime.chat_calls[-1]
    messages = answer_call["messages"]
    system = messages[0]["content"]
    assert len(messages) == 21  # 1 system + 20 conversation turns (19 recent + latest)
    assert "К4-МАРКЕР-интерес" in system
    assert "К4-МАРКЕР-предпочтение" in system
    assert "К4-МАРКЕР-цель" in system
    assert "К3-МАРКЕР-выжимка" in system
    assert "К6-МАРКЕР-одобренная-память" in system
    assert "<approved_memory_untrusted>" in system
    assert "<own_conversation_retrieval_untrusted>" not in system
    full_prompt = _prompt_text(messages)
    assert "К1-МАРКЕР-последняя-реплика" in full_prompt
    assert "К1-МАРКЕР-старый-архив" not in full_prompt
    assert "К7-МАРКЕР-ответ" not in full_prompt


# ------------------------------------------------------------------ Row 4
def test_row4_past_question_recalls_k1_with_adjacent_correction_k6_and_budget(matrix_env):
    """Row 4 (question about the past): recall finds K1 via K2, shows teacher correction next to the utterance, keeps K6 and respects budget."""
    env = matrix_env
    store = env.store

    def resolver(_payload, allowed_props):
        decision = {
            "in_scope": False,
            "uses_prior_context": False,
            "search_query": "",
            "social_turn": True,
            "personal_memory_recall": True,
        }
        return {k: v for k, v in decision.items() if k in allowed_props}

    # First check: recall + adjacent teacher correction + K6 at 16k.
    bundle = env.build_app(context_tokens=16384, resolver_fn=resolver)
    now = datetime.now(timezone.utc)
    _, old_sources = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=25),
        [("К1-МАРКЕР-исходная-реплика: решил 7 примеров про Сатурн.", "Отлично, записали про Сатурн.")],
    )
    store.correct_memory_source(
        LEARNER, old_sources[0],
        "К1-МАРКЕР-исправление: на самом деле решил 5 примеров про Сатурн.",
        env.teacher["id"],
        expected_revision=store.get_revision(LEARNER),
        expected_source_revision=store.get_learner_source_revision(LEARNER),
        client_correction_id="row4-corr-1",
    )
    for day_offset in range(7, 0, -1):
        _insert_historical_session(
            store, LEARNER, env.student["id"], now - timedelta(days=day_offset),
            [(f"Обычная реплика {day_offset}-a.", f"Ответ {day_offset}-a."),
             (f"Обычная реплика {day_offset}-b.", f"Ответ {day_offset}-b.")],
        )
    _seed_k6_approved_version(env, bundle, method="tail", marker_text="К6-МАРКЕР-одобренная-память")
    _seed_k7_lesson(UnifiedMemoryService(store, bundle.runtime), env.teacher["id"],
                    plan_marker="К7-МАРКЕР-план-Сатурн", answer_marker="К7-МАРКЕР-ответ")

    bundle.runtime.chat_calls.clear()
    env.recall_calls.clear()
    student_h = env.login(bundle.client, env.student)
    session_id = bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                    json={"topic_id": TOPIC, "client_session_id": "row4-s1"}).json()["learning_session_id"]
    resp = bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row4-recall-1",
        "messages": [{"role": "user", "content": "Помнишь, в прошлый раз я рассказывал про Сатурн и примеры?"}],
    })
    assert resp.status_code == 200, resp.text
    assert len(env.recall_calls) == 1
    system = bundle.runtime.chat_calls[-1]["messages"][0]["content"]
    assert "<approved_memory_untrusted>" in system
    assert "К6-МАРКЕР-одобренная-память" in system
    assert "К7-МАРКЕР-ответ" not in _prompt_text(bundle.runtime.chat_calls[-1]["messages"])
    assert "<own_conversation_retrieval_untrusted>" in system
    recall_json_text = system.split("<own_conversation_retrieval_untrusted>\n", 1)[1].split(
        "\n</own_conversation_retrieval_untrusted>", 1)[0]
    recall_payload = json.loads(recall_json_text)
    corrected_quotes = [q for q in recall_payload["messages"]
                        if "К1-МАРКЕР-исходная-реплика" in q["text"]]
    assert len(corrected_quotes) == 1
    assert corrected_quotes[0]["corrected"] is True
    assert corrected_quotes[0]["correction"] == {
        "author_role": "teacher",
        "text": "К1-МАРКЕР-исправление: на самом деле решил 5 примеров про Сатурн.",
    }

    # Second check: budget is respected at 8k (4000-byte recall limit, <= 16000-byte total prompt)
    # when the archive exceeds budget with long filler sessions.
    for idx in range(14):
        filler = (f"Длинный архив номер {idx}: Сатурн примеры тренировка "
                  + ("слово " * 140))
        _insert_historical_session(
            store, LEARNER, env.student["id"], now - timedelta(days=30 + idx),
            [(filler, "Ответ на длинный архив.")],
        )
    bundle_8k = env.build_app(context_tokens=8192, resolver_fn=resolver)
    env.recall_calls.clear()
    resp_8k = bundle_8k.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row4-recall-8k",
        "messages": [{"role": "user", "content": "Помнишь, в прошлый раз про Сатурн и 5 примеров?"}],
    })
    assert resp_8k.status_code == 200, resp_8k.text
    assert len(env.recall_calls) == 1
    assert env.recall_calls[0]["budget_bytes"] <= 4000
    answer_msgs = bundle_8k.runtime.chat_calls[-1]["messages"]
    _, prompt_budget = bound_conversation_prompt(answer_msgs, 8192, 192)
    assert prompt_budget["used_bytes"] <= prompt_budget["limit_bytes"] == (8192 - 192) * 2
    assert prompt_budget["omitted_message_count"] == 0
    retrieval_diag = resp_8k.json().get("conversation_retrieval") or {}
    assert retrieval_diag["diagnostics"]["budget_bytes"] <= 4000
    assert "К1-МАРКЕР-исходная-реплика" in answer_msgs[0]["content"]


def test_row4_study_question_with_past_cue_also_recalls_k1_and_correction(matrix_env):
    """Row 3/4 boundary: an in-scope study question with a past cue triggers curriculum_recall."""
    env = matrix_env
    store = env.store
    now = datetime.now(timezone.utc)
    _, old_sources = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=20),
        [("К1-МАРКЕР-дроби-ошибка: складывал 1/3 и 1/4 как 2/7.", "Рассмотрим общий знаменатель.")],
    )
    store.correct_memory_source(
        LEARNER, old_sources[0],
        "К1-МАРКЕР-дроби-исправление: общий знаменатель 12, сумма 7/12.",
        env.teacher["id"],
        expected_revision=store.get_revision(LEARNER),
        expected_source_revision=store.get_learner_source_revision(LEARNER),
        client_correction_id="row4-study-corr",
    )
    for day_offset in range(7, 0, -1):
        _insert_historical_session(
            store, LEARNER, env.student["id"], now - timedelta(days=day_offset),
            [(f"Промежуточный ход {day_offset}.", f"Ответ {day_offset}.")],
        )

    bundle = env.build_app()
    student_h = env.login(bundle.client, env.student)
    session_id = bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                    json={"topic_id": TOPIC, "client_session_id": "row4-study-s"}).json()["learning_session_id"]
    resp = bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row4-study-q",
        "messages": [{"role": "user", "content": "В прошлый раз мы решали дроби, какой был знаменатель 12?"}],
    })
    assert resp.status_code == 200, resp.text
    assert len(env.recall_calls) == 1
    system = bundle.runtime.chat_calls[-1]["messages"][0]["content"]
    assert "<own_conversation_retrieval_untrusted>" in system
    assert "К1-МАРКЕР-дроби-ошибка" in system
    assert "К1-МАРКЕР-дроби-исправление" in system


# ------------------------------------------------------------------ Row 5
def test_row5_creative_mode_searches_archive_only_when_needs_archive(matrix_env):
    """Row 5 (creative mode): archive recall runs only when resolver sets needs_archive=True."""
    env = matrix_env
    store = env.store
    now = datetime.now(timezone.utc)

    _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=20),
        [("К1-МАРКЕР-история: синий дракон Искорка полетел на северный маяк.",
          "Запомнил начало сказки про Искорку!")],
    )
    for day_offset in range(7, 0, -1):
        _insert_historical_session(
            store, LEARNER, env.student["id"], now - timedelta(days=day_offset),
            [(f"Занятие {day_offset}-a.", f"Ответ {day_offset}-a."),
             (f"Занятие {day_offset}-b.", f"Ответ {day_offset}-b.")],
        )

    state = {"needs_archive": False}

    def resolver(_payload, allowed_props):
        decision = {
            "in_scope": False,
            "uses_prior_context": False,
            "search_query": "",
            "social_turn": True,
            "creative_mode": True,
            "needs_archive": state["needs_archive"],
            "personal_memory_recall": False,
        }
        return {k: v for k, v in decision.items() if k in allowed_props}

    bundle = env.build_app(
        resolver_fn=resolver,
        social_reply="Дракон Искорка поднялся над облаками и увидел огни северного маяка.",
    )
    student_h = env.login(bundle.client, env.student)
    session_id = bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                    json={"topic_id": TOPIC, "client_session_id": "row5-creative"}).json()["learning_session_id"]

    # 1) needs_archive=False -> no archive search, older K1 story absent.
    resp_no = bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row5-no-archive",
        "messages": [{"role": "user", "content": "Придумай совсем новую сказку про пиратов!"}],
    })
    assert resp_no.status_code == 200, resp_no.text
    assert env.recall_calls == []
    assert bundle.rag.search_calls == []
    prompt_no = _prompt_text(bundle.runtime.chat_calls[-1]["messages"])
    assert "К1-МАРКЕР-история" not in prompt_no
    assert "Искорка" not in prompt_no
    assert "<own_conversation_retrieval_untrusted>" not in prompt_no

    # 2) needs_archive=True -> archive searched once, older K1 story enters prompt.
    state["needs_archive"] = True
    resp_yes = bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row5-with-archive",
        "messages": [{"role": "user", "content": "Продолжи нашу сказку про дракона Искорку и маяк!"}],
    })
    assert resp_yes.status_code == 200, resp_yes.text
    assert len(env.recall_calls) == 1
    assert bundle.rag.search_calls == []
    prompt_yes = _prompt_text(bundle.runtime.chat_calls[-1]["messages"])
    assert "<own_conversation_retrieval_untrusted>" in prompt_yes
    assert "К1-МАРКЕР-история" in prompt_yes
    assert "Искорка" in prompt_yes


# ------------------------------------------------------------------ Row 6
def test_row6_next_step_personal_memory_passes_approved_k1_and_k3_summaries(matrix_env):
    """Row 6 (teacher next_step, personal_memory): approved K1 sources and K3 session summaries (1 & 7) reach job input; unapproved/active do not."""
    env = matrix_env
    store = env.store
    now = datetime.now(timezone.utc)

    sess1, _ = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=2),
        [("К1-МАРКЕР-сессия1: понял числитель дроби.", "Молодец!")],
    )
    _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=1),
        [("К1-МАРКЕР-сессия2: сомневаюсь в знаменателе дроби.", "Разберём вместе.")],
    )
    store.add_memory_source(LEARNER, TOPIC, "К1-МАРКЕР-одобренная-заметка по дробям.",
                            "teacher", approved=True)
    store.add_memory_source(LEARNER, TOPIC, "К1-МАРКЕР-НЕОДОБРЕННАЯ-заметка",
                            "teacher", approved=False)
    _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(hours=1),
        [("К1-МАРКЕР-активная-сессия про дроби.", "Пока продолжаем.")],
        complete=False,
    )
    # Seed an LLM unified summary too to show personal_memory next_step uses K3 session_summary_versions
    # over selected approved K1 sources rather than bypassing K1 approval.
    _seed_k3_lesson_summary(store, sess1, next_step="К3-МАРКЕР-unified-шаг",
                            repeat="К3-МАРКЕР-unified-повтор")

    bundle = env.build_app()
    teacher_h = env.login(bundle.client, env.teacher)
    queued = bundle.client.post(f"/learners/{LEARNER}/next-step", headers=teacher_h, json={
        "topic_id": TOPIC,
        "method": "personal_memory",
        "request": "Что предложить дальше по дробям?",
    })
    assert queued.status_code == 202, queued.text
    finished = MemoryWorker(store, bundle.runtime).run_once()
    assert finished["status"] == "completed", finished.get("error")

    action_calls = [c for c in bundle.runtime.chat_calls
                    if "evidence_turn_ids" in ((c.get("format") or {}).get("schema", c.get("format") or {})).get("properties", {})]
    assert len(action_calls) == 1
    prompt = _prompt_text(action_calls[0]["messages"])
    for marker in ("К1-МАРКЕР-сессия1", "К1-МАРКЕР-сессия2", "К1-МАРКЕР-одобренная-заметка",
                   "Сводка завершённого занятия по выбранным исходным репликам"):
        assert marker in prompt
    for absent in ("К1-МАРКЕР-НЕОДОБРЕННАЯ-заметка", "К1-МАРКЕР-активная-сессия",
                   "К3-МАРКЕР-unified-шаг"):
        assert absent not in prompt
    assert _table_count(store, "session_summary_versions", LEARNER) >= 2


# ------------------------------------------------------------------ Row 7
def test_row7_process_session_writes_only_k3_k4_k5_and_run_metadata(matrix_env):
    """Row 7a (unified_memory.process_session): writes K3 summary, K4 personal change, K5 candidate (plus K8 run), and nothing else."""
    env = matrix_env
    store = env.store
    now = datetime.now(timezone.utc)

    session_id, src_ids = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(minutes=5),
        [
            ("Мне нравятся задачи про планету Нептун.", "Здорово!"),
            ("В примере всё ещё путаю знаменатели.", "Давай проверим знаменатель."),
            ("Опять складываю знаменатели вместо числителей.", "Посмотрим вместе."),
        ],
    )

    def extract_fn(payload):
        sources = {row["source_id"]: row for row in payload["chunk_sources_untrusted"]}
        assert set(src_ids) <= set(sources)
        return {
            "changes": [{
                "category": "interest",
                "operation": "add",
                "value": "планета Нептун",
                "scope": "durable",
                "explicit_durable": True,
                "source_id": src_ids[0],
                "evidence_text": "нравятся задачи про планету Нептун",
            }],
            "candidates": [{
                "category": "error_pattern",
                "proposed_value": {
                    "error_tag": "К5-МАРКЕР-путает-знаменатели",
                    "topic_id": TOPIC,
                    "note": "сложение дробей",
                },
                "source_id": src_ids[1],
                "evidence_text": "всё ещё путаю знаменатели",
                "supporting_evidence": {
                    "source_id": src_ids[2],
                    "evidence_text": "складываю знаменатели вместо числителей",
                },
            }],
        }

    bundle = env.build_app(
        chunk_summary={"studied": ["К3-МАРКЕР-дроби"], "achieved": ["К3-МАРКЕР-попытка"],
                       "repeat": ["К3-МАРКЕР-знаменатель"], "next_step": ["К3-МАРКЕР-шаг"]},
        extract_fn=extract_fn,
    )
    service = UnifiedMemoryService(store, bundle.runtime)
    watched_untouched = (
        "memory_sources", "learning_sessions", "learning_messages",
        "unified_conversation_chunks", "unified_conversation_chunk_sessions",
        "session_summary_versions", "conversation_summary_versions",
        "dialogue_catalog_scopes", "dialogue_catalog_chunks",
        "personal_graph_indexes", "personal_graph_source_embedding_cache",
        "memory_versions", "next_steps",
        "unified_lessons", "unified_lesson_assignments", "unified_lesson_states",
        "error_patterns", "competencies", "scaffolding",
        "unified_processing_claims",
    )
    before = {tbl: _table_count(store, tbl, LEARNER) for tbl in watched_untouched}
    card_before = store.get_card(LEARNER)

    result = service.process_session(LEARNER, env.teacher["id"], session_id, request_id="row7-proc")
    assert result["status"] == "completed"
    assert _table_count(store, "unified_summary_versions", LEARNER) == 1
    assert _table_count(store, "unified_personal_changes", LEARNER) == 1
    assert _table_count(store, "unified_academic_candidates", LEARNER) == 1
    assert _table_count(store, "unified_processing_runs", LEARNER) == 1
    assert "К3-МАРКЕР-шаг" in result["summary"]["text"]
    assert result["personal_changes"][0]["value"] == "планета Нептун"
    assert result["academic_candidates"][0]["proposed_value"]["error_tag"] == "К5-МАРКЕР-путает-знаменатели"
    after = {tbl: _table_count(store, tbl, LEARNER) for tbl in watched_untouched}
    assert after == before
    assert store.get_card(LEARNER) == card_before


def test_row7_session_complete_endpoint_and_worker_side_effects(matrix_env):
    """Row 7b (POST /learning-sessions/{id}/complete + worker): records what API + worker additionally create (K2 prewarm, K3 extractive summary, legacy memory_update K6 draft)."""
    env = matrix_env
    store = env.store

    def extract_fn(payload):
        s_ids = payload["source_ids"]
        return {
            "changes": [{
                "category": "interest", "operation": "add", "value": "планета Сатурн",
                "scope": "durable", "explicit_durable": True,
                "source_id": s_ids[0], "evidence_text": "нравятся задачи про планету Сатурн",
            }],
            "candidates": [],
        }

    bundle = env.build_app(
        chunk_summary={"studied": ["К3-МАРКЕР-тема"], "achieved": ["К3-МАРКЕР-успех"],
                       "repeat": ["К3-МАРКЕР-повтор"], "next_step": ["К3-МАРКЕР-далее"]},
        extract_fn=extract_fn,
    )
    student_h = env.login(bundle.client, env.student)
    session_id = bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                    json={"topic_id": TOPIC, "client_session_id": "row7-api"}).json()["learning_session_id"]
    resp = bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row7-turn-1",
        "messages": [{"role": "user", "content": "Мне нравятся задачи про планету Сатурн."}],
    })
    assert resp.status_code == 200, resp.text
    sources_before = _table_count(store, "memory_sources", LEARNER)
    card_before = store.get_card(LEARNER)

    completed = bundle.client.post(f"/learning-sessions/{session_id}/complete", headers=student_h)
    assert completed.status_code == 202, completed.text
    assert completed.json()["session_processing_status"] == "queued"

    worker = MemoryWorker(store, bundle.runtime)
    ran_kinds = []
    while (job := worker.run_once()) is not None:
        assert job["status"] == "completed", job.get("error")
        ran_kinds.append(job["kind"])

    assert set(ran_kinds) == {"memory_update", "session_process"}
    assert _table_count(store, "unified_summary_versions", LEARNER) == 1
    assert _table_count(store, "unified_personal_changes", LEARNER) == 1
    # API completion also updates K3 extractive summaries, prewarms K2 chunks, and enqueues legacy tail memory_update (unapproved K6).
    assert _table_count(store, "session_summary_versions", LEARNER) >= 1
    assert _table_count(store, "unified_conversation_chunks", LEARNER) >= 1
    assert _table_count(store, "memory_versions", LEARNER) == 1
    assert _table_count(store, "memory_sources", LEARNER) == sources_before
    assert _table_count(store, "unified_lessons", LEARNER) == 0
    assert store.get_card(LEARNER)["interests"] == card_before["interests"]


# ------------------------------------------------------------------ Row 8
def test_row8_history_export_contains_k1_k3_k4_k5_k7_without_k2_k6_k8(matrix_env):
    """Row 8a (export): teacher export includes K1 (+ corrections + standalone notes), K3, K4, K5, K7 (+ answers), and excludes K2, K6, K8."""
    env = matrix_env
    store = env.store
    bundle = env.build_app()
    service = UnifiedMemoryService(store, bundle.runtime)
    now = datetime.now(timezone.utc)

    _set_card(store, LEARNER, interests=["К4-МАРКЕР-интерес"], goal_text="К4-МАРКЕР-цель")
    session_id, src_ids = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=2),
        [("К1-МАРКЕР-реплика", "К1-МАРКЕР-ассистент")],
    )
    store.correct_memory_source(
        LEARNER, src_ids[0], "К1-МАРКЕР-исправление", env.teacher["id"],
        expected_revision=store.get_revision(LEARNER),
        expected_source_revision=store.get_learner_source_revision(LEARNER),
        client_correction_id="row8-corr",
    )
    store.add_memory_source(LEARNER, TOPIC, "К1-МАРКЕР-отдельная-заметка", "teacher", approved=True)
    lesson = _seed_k7_lesson(service, env.teacher["id"], plan_marker="К7-МАРКЕР-план",
                             answer_marker="К7-МАРКЕР-ответ", attach_session_id=session_id)
    _seed_k7_lesson(service, env.teacher["id"], plan_marker="К7-МАРКЕР-отдельный-план",
                    answer_marker="К7-МАРКЕР-отдельный-ответ")
    _seed_k3_lesson_summary(store, session_id, next_step="К3-МАРКЕР-следующий-шаг",
                            repeat="К3-МАРКЕР-повтор")
    _seed_k4_change_and_error(store, service, LEARNER, env.teacher["id"], session_id,
                              pref_value="К4-МАРКЕР-изменение", accepted_error=None,
                              pending_note="К5-МАРКЕР-гипотеза")
    # Seed K2, K6 (version + next_step), and K8 markers that must NOT leak into history export.
    k6_job = store.enqueue_memory_job(LEARNER, TOPIC, "next_step", {"request": "К8-МАРКЕР-задача"},
                                      actor_id=env.teacher["id"])
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.unified_conversation_chunks
            (learner_id, actor_id, chunk_key, chunk_recipe, session_id, chunk_index, chunk_start,
             chunk_end, text, source_ids, spans, search_document)
            VALUES (%s, %s, 'k2-export', 'recipe', %s, 0, 0, 10, 'К2-МАРКЕР-чанк', '[]', '[]', to_tsvector('К2'))""",
            (LEARNER, str(env.student["id"]), session_id))
        cur.execute("""INSERT INTO teachcopilot.memory_versions
            (learner_id, topic_id, base_revision, source_revision, state, context, approved, job_id)
            VALUES (%s, %s, 1, 0, %s, %s, TRUE, %s) RETURNING id""",
            (LEARNER, TOPIC, Json({"method": "tail", "topic_id": TOPIC}),
             Json({"text": "К6-МАРКЕР-версия", "sources": [], "evidence_ids": []}), k6_job["id"]))
        k6_ver_id = cur.fetchone()["id"]
        cur.execute("""INSERT INTO teachcopilot.next_steps
            (learner_id, topic_id, base_revision, source_revision, method, result, memory_version_id, job_id)
            VALUES (%s, %s, 1, 0, 'tail', %s, %s, %s)""",
            (LEARNER, TOPIC, Json({"reason": "К6-МАРКЕР-шаг"}), k6_ver_id, k6_job["id"]))

    teacher_h = env.login(bundle.client, env.teacher)
    json_resp = bundle.client.get(f"/learners/{LEARNER}/history/export",
                                  params={"format": "json"}, headers=teacher_h)
    assert json_resp.status_code == 200, json_resp.text
    md_resp = bundle.client.get(f"/learners/{LEARNER}/history/export",
                                params={"format": "md"}, headers=teacher_h)
    assert md_resp.status_code == 200, md_resp.text

    data = json_resp.json()
    assert data["sessions"][0]["lesson"]["lesson_id"] == lesson["lesson_id"]
    for body in (json_resp.text, md_resp.text):
        for expected in (
            "К1-МАРКЕР-реплика", "К1-МАРКЕР-исправление", "К1-МАРКЕР-отдельная-заметка",
            "К3-МАРКЕР-следующий-шаг", "К4-МАРКЕР-интерес", "К4-МАРКЕР-изменение",
            "К5-МАРКЕР-гипотеза", "К7-МАРКЕР-план", "К7-МАРКЕР-ответ",
            "К7-МАРКЕР-отдельный-план", "К7-МАРКЕР-отдельный-ответ",
        ):
            assert expected in body
        for excluded in ("К2-МАРКЕР-чанк", "К6-МАРКЕР-версия", "К6-МАРКЕР-шаг", "К8-МАРКЕР-задача"):
            assert excluded not in body


def test_row8_erase_removes_all_k1_to_k8_for_learner_keeping_other_learner(matrix_env):
    """Row 8b (erase): erase leaves 0 rows in K1-K8 (and SQLite journals) for the target learner without touching another learner."""
    env = matrix_env
    store = env.store
    Archive(store.dsn).initialize()
    bundle = env.build_app()
    service = UnifiedMemoryService(store, bundle.runtime)
    now = datetime.now(timezone.utc)

    def seed_all_classes(learner_id, student_acc):
        _set_card(store, learner_id, interests=[f"К4-{learner_id}"], goal_text="цель")
        session_id, _ = _insert_historical_session(
            store, learner_id, student_acc["id"], now - timedelta(days=1),
            [(f"К1-{learner_id}", "ответ")],
        )
        _seed_k7_lesson_raw(store, learner_id, env.teacher["id"], session_id)
        _seed_k4_change_and_error(store, service, learner_id, env.teacher["id"], session_id,
                                  pref_value=f"К4-изм-{learner_id}", accepted_error=None,
                                  pending_note=f"К5-{learner_id}")
        run_id = str(uuid4())
        with store._connect() as conn, conn.cursor() as cur:
            cur.execute("""INSERT INTO teachcopilot.unified_processing_runs
                (id, learner_id, session_id, status, source_fingerprint, prompt_recipe, model_identity, request_id)
                VALUES (%s, %s, %s, 'completed', %s, 'recipe', 'model', %s)""",
                (run_id, learner_id, session_id, f"fp-{run_id}", f"req-{run_id}"))
            cur.execute("""INSERT INTO teachcopilot.unified_summary_versions
                (learner_id, session_id, run_id, version_index, input_fingerprint, text)
                VALUES (%s, %s, %s, 1, %s, %s)""",
                (learner_id, session_id, run_id, f"sum-{run_id}", f"К3-{learner_id}"))
            cur.execute("""INSERT INTO teachcopilot.unified_conversation_chunks
                (learner_id, actor_id, chunk_key, chunk_recipe, session_id, chunk_index, chunk_start,
                 chunk_end, text, source_ids, spans, search_document)
                VALUES (%s, %s, %s, 'recipe', %s, 0, 0, 5, %s, '[]', '[]', to_tsvector('text'))""",
                (learner_id, str(student_acc["id"]), f"chk-{learner_id}", session_id, f"К2-{learner_id}"))
            cur.execute("""INSERT INTO teachcopilot.session_summary_versions
                (learner_id, kind, learning_session_id, scope_fingerprint, input_fingerprint, algorithm, payload)
                VALUES (%s, 'session', %s, 'scope', %s, 'recipe', '{}')""",
                (learner_id, session_id, f"ssv-{learner_id}"))
            cur.execute("""INSERT INTO teachcopilot.conversation_summary_versions
                (learner_id, actor_id, kind, scope_fingerprint, input_fingerprint, algorithm, source_watermark, payload)
                VALUES (%s, %s::uuid, 'rolling7', 'scope', %s, 'recipe', 1, '{}')""",
                (learner_id, str(student_acc["id"]), f"csv-{learner_id}"))
            cur.execute("""INSERT INTO teachcopilot.source_snapshots
                (source_kind, source_key, source_version, source_file, payload)
                VALUES ('learner_card', %s, 'v1', 'card.json', %s)""",
                (learner_id, Json({"learner_id": learner_id})))
            cur.execute("""INSERT INTO teachcopilot.error_patterns
                (learner_id, topic_id, subject, error_tag, count)
                VALUES (%s, %s, 'math', %s, 1)""", (learner_id, TOPIC, f"err-{learner_id}"))
        job = store.enqueue_memory_job(learner_id, TOPIC, "next_step", {"request": "x"},
                                       actor_id=env.teacher["id"])
        identity = database_fingerprint(store.dsn)
        chat_j = ChatResponseJournal(bundle.settings.chat_response_journal_path, identity)
        req_id = chat_j.begin_request(actor_id=str(student_acc["id"]), learner_id=learner_id, job_id=job["id"])
        chat_call = chat_j.prepare(request_id=req_id, purpose="chat", backend="fake")
        chat_j.record(chat_call, outcome="returned", raw_response=f"К8-chat-{learner_id}")
        work_j = MemoryResponseJournal(bundle.settings.memory_response_journal_path, identity)
        work_call = work_j.prepare(job_id=job["id"], worker_id="w", purpose="test", call_index=1)
        work_j.record(work_call, outcome="returned", raw_response=f"К8-worker-{learner_id}")
        return chat_j, work_j

    chat_j, work_j = seed_all_classes(LEARNER, env.student)
    seed_all_classes(OTHER_LEARNER, env.other_student)

    all_erase_tables = [*_MEMORY_ERASE_TABLES, *(f"nirs_personal_memory.{t}" for t in _GRAPH_ARCHIVE_TABLES)]
    other_before = {t: _table_count(store, t, OTHER_LEARNER) for t in (*all_erase_tables, "learners", "error_patterns")}

    teacher_h = env.login(bundle.client, env.teacher)
    erase_soft = bundle.client.post(f"/learners/{LEARNER}/memory/erase", headers=teacher_h,
                                    json={"confirm_learner_id": LEARNER, "full": False})
    assert erase_soft.status_code == 200, erase_soft.text
    for tbl in all_erase_tables:
        assert _table_count(store, tbl, LEARNER) == 0, tbl
    assert [row["learner_id"] for row in chat_j.list_calls()] == [OTHER_LEARNER]
    assert len(work_j.list_calls()) == 1
    assert store.get_card(LEARNER) is not None  # full=False preserves learner card

    erase_full = bundle.client.post(f"/learners/{LEARNER}/memory/erase", headers=teacher_h,
                                    json={"confirm_learner_id": LEARNER, "full": True})
    assert erase_full.status_code == 200, erase_full.text
    for tbl in (*all_erase_tables, *_LEARNER_CARD_TABLES, "learners"):
        assert _table_count(store, tbl, LEARNER) == 0, tbl
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM teachcopilot.source_snapshots WHERE source_key=%s", (LEARNER,))
        assert cur.fetchone()["n"] == 0
    other_after = {t: _table_count(store, t, OTHER_LEARNER) for t in (*all_erase_tables, "learners", "error_patterns")}
    assert other_after == other_before


def _seed_k7_lesson_raw(store, learner_id: str, teacher_id: str, session_id: str):
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.unified_lessons
            (learner_id, topic_id, minutes, lesson_text, answers_text, validation, request_id, created_by)
            VALUES (%s, %s, 20, %s, 'ans', '{}'::jsonb, %s, %s) RETURNING id""",
            (learner_id, TOPIC, f"К7-{learner_id}", f"lreq-{uuid4().hex}", str(teacher_id)))
        lesson_id = cur.fetchone()["id"]
        cur.execute("""INSERT INTO teachcopilot.unified_lesson_states (learning_session_id, learner_id, lesson_id)
            VALUES (%s, %s, %s)""", (session_id, learner_id, lesson_id))
        cur.execute("""INSERT INTO teachcopilot.unified_lesson_assignments
            (learner_id, lesson_id, lesson_revision, learning_session_id, assigned_by, request_id)
            VALUES (%s, %s, 1, %s, %s, %s)""",
            (learner_id, lesson_id, session_id, str(teacher_id), f"areq-{uuid4().hex}"))


# ------------------------------------------------------------------ Row 9
def test_row9_memory_disabled_excludes_k3_to_k7_from_prompts_and_skips_session_process(matrix_env):
    """Row 9 (personal_memory_enabled=False): free chat and lesson generation prompts contain no K3-K7 markers, and session completion creates no session_process job."""
    env = matrix_env
    store = env.store
    on_bundle = env.build_app(personal_memory_enabled=True)
    service = UnifiedMemoryService(store, on_bundle.runtime)
    now = datetime.now(timezone.utc)

    _set_card(store, LEARNER, interests=["К4-МАРКЕР-интерес"], goal_text="К4-МАРКЕР-цель")
    old_session, _ = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=2),
        [("К1-МАРКЕР-прошлая-реплика", "К1-МАРКЕР-прошлый-ответ")],
    )
    _seed_k7_lesson(service, env.teacher["id"], plan_marker="К7-МАРКЕР-план",
                    answer_marker="К7-МАРКЕР-ответ", attach_session_id=old_session)
    _seed_k3_lesson_summary(store, old_session, next_step="К3-МАРКЕР-следующий-шаг",
                            repeat="К3-МАРКЕР-повтор")
    _seed_k4_change_and_error(store, service, LEARNER, env.teacher["id"], old_session,
                              pref_value="К4-МАРКЕР-предпочтение",
                              accepted_error="К4-МАРКЕР-ошибка",
                              pending_note="К5-МАРКЕР-гипотеза")
    _seed_k6_approved_version(env, on_bundle, method="tail", marker_text="К6-МАРКЕР-версия")

    off_bundle = env.build_app(personal_memory_enabled=False)
    student_h = env.login(off_bundle.client, env.student)
    teacher_h = env.login(off_bundle.client, env.teacher)
    env.recall_calls.clear()

    # 1) Free chat (even with a past cue): no K3-K7 markers in resolver or answer prompt, no recall.
    session_id = off_bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                        json={"topic_id": TOPIC, "client_session_id": "row9-off"}).json()["learning_session_id"]
    first = off_bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row9-c1",
        "messages": [{"role": "user", "content": "Запомни секретное слово К1-МАРКЕР-текущей-сессии"}],
    })
    assert first.status_code == 200, first.text
    first_turn_calls = len(off_bundle.runtime.chat_calls)
    second = off_bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row9-c2",
        "messages": [{"role": "user", "content": "Помнишь, в прошлый раз про дроби?"}],
    })
    assert second.status_code == 200, second.text
    assert off_bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": session_id,
        "client_message_id": "row9-pm",
        "messages": [{"role": "user", "content": "Дроби"}],
        "metadata": {"memory_method": "personal_memory"},
    }).status_code == 503
    assert env.recall_calls == []

    # 2) Lesson generation: no K3-K7 markers or card interests/goals in prompt.
    queued = off_bundle.client.post(f"/learners/{LEARNER}/lessons", headers=teacher_h,
                                    json={"topic_id": TOPIC, "minutes": 20, "client_request_id": "row9-gen"})
    assert queued.status_code == 202, queued.text
    worker = MemoryWorker(store, off_bundle.runtime)
    gen_job = worker.run_once()
    assert gen_job["status"] == "completed", gen_job.get("error")

    forbidden_derived = (
        "К1-МАРКЕР-прошлая-реплика",
        "К3-МАРКЕР-следующий-шаг", "К3-МАРКЕР-повтор",
        "К4-МАРКЕР-интерес", "К4-МАРКЕР-цель", "К4-МАРКЕР-предпочтение", "К4-МАРКЕР-ошибка",
        "К5-МАРКЕР-гипотеза", "К6-МАРКЕР-версия", "К7-МАРКЕР-план", "К7-МАРКЕР-ответ",
    )
    for idx, call in enumerate(off_bundle.runtime.chat_calls):
        text = _prompt_text(call["messages"])
        for marker in forbidden_derived:
            assert marker not in text
        if idx >= first_turn_calls:
            # Later turns and lesson generation must not receive prior turns of the current session either.
            assert "К1-МАРКЕР-текущей-сессии" not in text

    # 3) Session completion: status disabled, zero session_process jobs, no new K3 summaries, worker cancels legacy job without model calls.
    calls_before_complete = len(off_bundle.runtime.chat_calls)
    unified_summaries_before = _table_count(store, "unified_summary_versions", LEARNER)
    session_summaries_before = _table_count(store, "session_summary_versions", LEARNER)
    completed = off_bundle.client.post(f"/learning-sessions/{session_id}/complete", headers=student_h)
    assert completed.status_code == 202, completed.text
    assert completed.json()["session_processing_status"] == "disabled"
    assert _table_count(store, "unified_summary_versions", LEARNER) == unified_summaries_before
    assert _table_count(store, "session_summary_versions", LEARNER) == session_summaries_before
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM teachcopilot.memory_jobs WHERE learner_id=%s AND kind='session_process'",
                    (LEARNER,))
        assert cur.fetchone()["n"] == 0
    while (job := worker.run_once()) is not None:
        assert job["status"] == "failed" and "personal_memory_disabled" in job["error"]
    assert len(off_bundle.runtime.chat_calls) == calls_before_complete
    assert off_bundle.runtime.embed_calls == []


def test_row9_memory_disabled_guided_lesson_keeps_k7_plan_without_k3_to_k6(matrix_env):
    """Section 4 exception: when personal_memory_enabled=False, guided lesson keeps the attached K7 plan (without answers) while dropping K3-K6."""
    env = matrix_env
    store = env.store
    on_bundle = env.build_app(personal_memory_enabled=True)
    service = UnifiedMemoryService(store, on_bundle.runtime)
    now = datetime.now(timezone.utc)

    _set_card(store, LEARNER, interests=["К4-МАРКЕР-интерес"], goal_text="К4-МАРКЕР-цель")
    old_session, _ = _insert_historical_session(
        store, LEARNER, env.student["id"], now - timedelta(days=2),
        [("К1-МАРКЕР-прошлая-реплика", "ответ")],
    )
    _seed_k3_lesson_summary(store, old_session, next_step="К3-МАРКЕР-следующий-шаг",
                            repeat="К3-МАРКЕР-повтор")
    _seed_k4_change_and_error(store, service, LEARNER, env.teacher["id"], old_session,
                              pref_value="К4-МАРКЕР-предпочтение", accepted_error="К4-МАРКЕР-ошибка",
                              pending_note="К5-МАРКЕР-гипотеза")
    _seed_k6_approved_version(env, on_bundle, method="tail", marker_text="К6-МАРКЕР-версия")

    off_bundle = env.build_app(personal_memory_enabled=False)
    student_h = env.login(off_bundle.client, env.student)
    active_session = off_bundle.client.post(f"/learners/{LEARNER}/learning-sessions", headers=student_h,
                                            json={"topic_id": TOPIC, "client_session_id": "row9-guided"}).json()["learning_session_id"]
    _seed_k7_lesson(service, env.teacher["id"], plan_marker="К7-МАРКЕР-план",
                    answer_marker="К7-МАРКЕР-ответ", attach_session_id=active_session)

    reply = off_bundle.client.post("/v1/chat/completions", headers=student_h, json={
        "learning_session_id": active_session,
        "client_message_id": "row9-g1",
        "messages": [{"role": "user", "content": "Начнём урок"}],
        "metadata": {"lesson_mode": "guided"},
    })
    assert reply.status_code == 200, reply.text
    prompt = _prompt_text(off_bundle.runtime.chat_calls[-1]["messages"])
    assert "К7-МАРКЕР-план" in prompt
    for absent in ("К7-МАРКЕР-ответ", "К7-МАРКЕР-ответ-ключ", "К1-МАРКЕР-прошлая-реплика",
                   "К3-МАРКЕР-следующий-шаг", "К4-МАРКЕР-интерес", "К4-МАРКЕР-цель",
                   "К4-МАРКЕР-предпочтение", "К4-МАРКЕР-ошибка", "К5-МАРКЕР-гипотеза", "К6-МАРКЕР-версия"):
        assert absent not in prompt
