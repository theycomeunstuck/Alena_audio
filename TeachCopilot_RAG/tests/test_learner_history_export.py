"""Teacher history downloads read the canonical learner archive."""
from fastapi.testclient import TestClient

from local_app.api import create_app
from local_app.auth import hash_password
from local_app.lesson_agent.prompts import SUMMARY_HEADINGS
from local_app.session_summaries import get_or_build_summaries
from tests.test_unified_memory_postgres import (
    FakeRuntime, LEARNER, LESSON_TEXT, OTHER_LEARNER, TOPIC, VALIDATION,
    RecordingModelCall, accounts, build_service, exchange, new_session,
    seeded_completed_session, unified_store,
)


def _headers(client, account, password):
    response = client.post("/auth/login", json={"email": account["email"], "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_teacher_history_export_includes_both_sessions_and_scopes_all_records(unified_store, accounts):
    store = unified_store
    teacher_id = accounts.teacher["id"]
    service = build_service(store, accounts, model_call=RecordingModelCall())
    first = seeded_completed_session(store, accounts)
    lesson = service.save_lesson(LEARNER, teacher_id, topic_id=TOPIC, minutes=30,
                                 lesson_text=LESSON_TEXT, answers_text="Ключ учителя",
                                 validation=VALIDATION, request_id="export-lesson", memory_revision=None)
    confirmed = service.confirm_lesson(LEARNER, teacher_id, lesson["lesson_id"],
                                       expected_revision=1, request_id="export-confirm")
    # Attach through the normal active-session workflow, then close the session.
    second = new_session(store, accounts)
    service.attach_lesson(LEARNER, teacher_id, second, lesson["lesson_id"], request_id="export-attach")
    exchange(store, accounts, second, "second", "Дробь одна вторая.", "Запишем результат.")
    store.complete_learning_session(second, LEARNER, accounts.student["id"])
    get_or_build_summaries(store, LEARNER, limit=1)

    processed = service.process_session(LEARNER, teacher_id, first, request_id="export-process")
    assert processed["personal_changes"] and processed["academic_candidates"]
    original = store.unified_session_snapshot(LEARNER, first)["sources"][0]
    correction = store.correct_memory_source(
        LEARNER, original["source_id"], "Уточнение учителя про хомяка.", teacher_id,
        expected_revision=store.get_revision(LEARNER),
        expected_source_revision=store.get_learner_source_revision(LEARNER),
        client_correction_id="export-correction")["source"]
    candidate = processed["academic_candidates"][0]
    store.decide_academic_candidate(LEARNER, candidate["candidate_id"], "rejected", teacher_id)
    foreign = new_session(store, accounts, learner=OTHER_LEARNER, actor=teacher_id)
    store.reserve_chat_message(foreign, OTHER_LEARNER, "foreign", "Чужая закрытая реплика.",
                               teacher_id, author_role="teacher")
    with store._connect() as conn, conn.cursor() as cur:
        store._memory_source(cur, LEARNER, TOPIC, teacher_id, "Реплика учителя в занятии.",
                             session_id=second)

    client = TestClient(create_app(store=store, runtime=FakeRuntime()))
    headers = _headers(client, accounts.teacher, accounts.password)
    path = f"/learners/{LEARNER}/history/export"
    response = client.get(path, params={"format": "json"}, headers=headers)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-disposition"].endswith('"learner-history.json"')
    data = response.json()
    assert data["learner_id"] == LEARNER and data["truncated"] is False
    assert data["fast_memory"]["method"] == "unified_fast_memory"
    one, two = data["sessions"]
    assert [row["session_id"] for row in (one, two)] == [first, second]
    assert one["topic_id"] == TOPIC and one["created_at"] and one["completed_at"]
    assert [row["author_role"] for row in one["transcript"]] == ["student", "assistant"] * 3
    utterance = one["transcript"][0]
    assert utterance["text"] == original["text"] and utterance["created_at"]
    fix, = utterance["corrections"]
    assert fix["source_id"] == correction["id"] and fix["text"] == correction["content"]
    assert fix["author_role"] == "teacher" and fix["created_at"]
    assert all(heading in one["summary"]["text"] for heading in SUMMARY_HEADINGS)
    assert one["personal_changes"][0]["status"] == processed["personal_changes"][0]["status"]
    assert one["academic_candidates"][0]["status"] == "rejected"
    assert two["lesson"]["lesson_id"] == lesson["lesson_id"]
    assert two["lesson"]["revision"] == confirmed["revision"]
    assert two["lesson"]["lesson_text"] == LESSON_TEXT and two["lesson"]["answers_text"] == "Ключ учителя"
    assert two["lesson"]["task_catalog"]["items"]
    assert two["summary"]["text"].startswith("Занятие завершено")
    assert [row["author_role"] for row in two["transcript"]] == ["student", "assistant", "teacher"]
    assert foreign not in response.text and "Чужая закрытая реплика." not in response.text
    assert OTHER_LEARNER not in response.text

    markdown = client.get(path, params={"format": "md"}, headers=headers)
    assert markdown.status_code == 200, markdown.text
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert markdown.headers["content-disposition"].endswith('"learner-history.md"')
    assert markdown.text.index("Быстрая память") < markdown.text.index(original["text"])
    assert (markdown.text.index(original["text"]) < markdown.text.index(correction["content"])
            < markdown.text.index(one["transcript"][1]["text"]) < markdown.text.index("Ключ учителя"))
    assert all(heading in markdown.text for heading in SUMMARY_HEADINGS)
    assert "rejected" in markdown.text and "Чужая закрытая реплика." not in markdown.text

    for account in (accounts.student, accounts.outsider):
        forbidden = _headers(client, account, accounts.password)
        for fmt in ("json", "md"):
            assert client.get(path, params={"format": fmt}, headers=forbidden).status_code == 403
    admin = store.create_account("history-admin@synthetic.test", "Admin",
                                 hash_password(accounts.password), "admin")
    assert client.get(path, headers=_headers(client, admin, accounts.password)).json() == data


def test_history_export_caps_utf8_bytes_and_keeps_complete_utterances(unified_store, accounts, monkeypatch):
    from local_app import learner_history_export

    store = unified_store
    first = new_session(store, accounts)
    exchange(store, accounts, first, "first", "Первая короткая реплика.", "Короткий ответ.")
    exchange(store, accounts, first, "long", "Длинная реплика. " * 1200, "Ещё ответ.")
    store.complete_learning_session(first, LEARNER, accounts.student["id"])
    second = new_session(store, accounts)
    exchange(store, accounts, second, "second", "Поздняя реплика.", "Поздний ответ.")

    client = TestClient(create_app(store=store, runtime=FakeRuntime()))
    headers = _headers(client, accounts.teacher, accounts.password)
    path = f"/learners/{LEARNER}/history/export"
    monkeypatch.setattr(learner_history_export, "MAX_EXPORT_BYTES", 8000)
    for fmt in ("json", "md"):
        response = client.get(path, params={"format": fmt}, headers=headers)
        assert response.status_code == 200 and len(response.content) <= 8000
        assert "Первая короткая реплика." in response.text and "Короткий ответ." in response.text
        assert "Длинная реплика." not in response.text and "Поздняя реплика." not in response.text
        assert "Выгрузка сокращена" in response.text
        if fmt == "json":
            data = response.json()
            assert data["truncated"] is True
            assert len(data["sessions"]) == 1 and len(data["sessions"][0]["transcript"]) == 2
            assert "size_limit" in data["truncation_reasons"] and data["next_offset"] == 1


def _export(client, headers, **params):
    return client.get(f"/learners/{LEARNER}/history/export", params=params, headers=headers)


def test_history_export_renders_accepted_academic_facts_absent_from_the_card(unified_store, accounts):
    store = unified_store
    teacher_id = accounts.teacher["id"]
    service = build_service(store, accounts)
    session_id = seeded_completed_session(store, accounts)
    values = (("error_pattern", {"error_tag": "складывает знаменатели", "topic_id": TOPIC}),
              ("knowledge_observation", {"note": "уверенно сравнивает равные числители", "topic_id": TOPIC}),
              ("learning_goal", {"goal": "объяснять сравнение вслух", "topic_id": TOPIC}))
    candidates = [store.insert_academic_candidate(LEARNER, category=category, proposed_value=value,
                                                  session_id=session_id)
                  for category, value in values]
    reviewed = service.review_changes(
        LEARNER, teacher_id, request_id="accept-facts",
        expected_revision=store.get_unified_changes_revision(LEARNER),
        actions=[{"id": str(row["id"]), "action": "accept"} for row in candidates])
    assert reviewed["applied"] == 3

    client = TestClient(create_app(store=store, runtime=FakeRuntime()))
    headers = _headers(client, accounts.teacher, accounts.password)
    response = _export(client, headers, format="md")
    assert response.status_code == 200, response.text
    fast = response.text.split("## 2", 1)[0]
    assert "Ошибка – складывает знаменатели (подтверждена учителем)" in fast
    assert f"Наблюдение по теме {TOPIC} – подтверждено учителем. уверенно сравнивает равные числители" in fast
    assert "Цель – объяснять сравнение вслух" in fast
    assert _export(client, headers, format="json").status_code == 200


def _dated_archive(store, accounts, service):
    """Three sessions with a standalone note and an unattached lesson plan between them."""
    teacher_id = accounts.teacher["id"]

    def session(name):
        session_id = new_session(store, accounts)
        exchange(store, accounts, session_id, name, f"Реплика занятия {name}.", f"Ответ {name}.")
        store.complete_learning_session(session_id, LEARNER, accounts.student["id"])
        return session_id

    first = session("один")
    note = store.add_memory_source(LEARNER, TOPIC, "Отдельная заметка учителя про числовую прямую.",
                                   teacher_id, approved=True)
    fix = store.correct_memory_source(
        LEARNER, note["id"], "Исправление отдельной заметки.", teacher_id,
        expected_revision=store.get_revision(LEARNER),
        expected_source_revision=store.get_learner_source_revision(LEARNER),
        client_correction_id="standalone-fix")["source"]
    second = session("два")
    plan = service.save_lesson(LEARNER, teacher_id, topic_id=TOPIC, minutes=30,
                               lesson_text=LESSON_TEXT, answers_text="Ключ свободного плана",
                               validation=VALIDATION, request_id="free-plan", memory_revision=None)
    service.confirm_lesson(LEARNER, teacher_id, plan["lesson_id"], expected_revision=1,
                           request_id="free-plan-confirm")
    third = session("три")
    with store._connect() as conn, conn.cursor() as cur:
        # Spread the archive over distinct learner days. Sources are immutable
        # in the product, so the disposable database lifts the trigger here.
        cur.execute("ALTER TABLE teachcopilot.memory_sources DISABLE TRIGGER USER")
        for table, key, value, day in (
                ("learning_sessions", "id", first, "2026-01-10"),
                ("memory_sources", "id", note["id"], "2026-02-10"),
                ("memory_sources", "id", fix["id"], "2026-02-11"),
                ("learning_sessions", "id", second, "2026-03-10"),
                ("unified_lessons", "id", plan["lesson_id"], "2026-04-10"),
                ("learning_sessions", "id", third, "2026-05-10")):
            cur.execute(f"UPDATE teachcopilot.{table} SET created_at=%s WHERE {key}=%s",
                        (day + "T12:00:00+00:00", value))
        cur.execute("ALTER TABLE teachcopilot.memory_sources ENABLE TRIGGER USER")
    return {"sessions": [first, second, third], "note": note, "fix": fix, "plan": plan}


def test_history_export_includes_standalone_sources_and_unattached_plans_in_order(unified_store, accounts):
    store = unified_store
    service = build_service(store, accounts)
    archive = _dated_archive(store, accounts, service)
    client = TestClient(create_app(store=store, runtime=FakeRuntime()))
    headers = _headers(client, accounts.teacher, accounts.password)

    data = _export(client, headers, format="json").json()
    assert data["truncated"] is False and data["truncation_reasons"] == []
    note, = data["standalone_notes"]
    assert note["source_id"] == archive["note"]["id"]
    assert note["text"] == archive["note"]["content"] and note["author_role"] == "teacher"
    assert [row["source_id"] for row in note["corrections"]] == [archive["fix"]["id"]]
    plan, = data["lesson_plans"]
    assert plan["lesson_id"] == archive["plan"]["lesson_id"] and plan["status"] == "approved"
    assert plan["lesson_text"] == LESSON_TEXT and plan["answers_text"] == "Ключ свободного плана"
    assert [row["session_id"] for row in data["sessions"]] == archive["sessions"]

    text = _export(client, headers, format="md").text
    order = ["Реплика занятия один.", "Отдельная заметка учителя про числовую прямую.",
             "Исправление отдельной заметки.", "Реплика занятия два.", "Ключ свободного плана",
             "Реплика занятия три."]
    assert [text.count(item) for item in order] == [1] * len(order)
    assert sorted(order, key=text.index) == order

    # A draft that nobody approved is not exported, and the export says so.
    service.save_lesson(LEARNER, accounts.teacher["id"], topic_id=TOPIC, minutes=20,
                        lesson_text="# План\nНеутверждённый черновик.", answers_text="",
                        validation=VALIDATION, request_id="draft-plan", memory_revision=None)
    data = _export(client, headers, format="json").json()
    assert len(data["lesson_plans"]) == 1
    assert data["truncated"] is True and data["truncation_reasons"] == ["unapproved_lessons_omitted"]


def test_history_export_pages_and_date_ranges_cover_the_whole_archive(unified_store, accounts, monkeypatch):
    from local_app import learner_history_export

    store = unified_store
    archive = _dated_archive(store, accounts, build_service(store, accounts))
    first, second, third = archive["sessions"]
    client = TestClient(create_app(store=store, runtime=FakeRuntime()))
    headers = _headers(client, accounts.teacher, accounts.password)

    def part(**params):
        response = _export(client, headers, format="json", **params)
        assert response.status_code == 200, response.text
        data = response.json()
        return (data, [row["session_id"] for row in data["sessions"]],
                [row["source_id"] for row in data["standalone_notes"]],
                [row["lesson_id"] for row in data["lesson_plans"]])

    note, plan = archive["note"]["id"], archive["plan"]["lesson_id"]
    data, sessions, notes, plans = part(limit=1)
    assert (sessions, notes, plans) == ([first], [note], [])
    assert data["truncated"] is True and data["truncation_reasons"] == ["session_limit"]
    assert data["next_offset"] == 1
    data, sessions, notes, plans = part(offset=1, limit=1)
    assert (sessions, notes, plans) == ([second], [], [plan])
    assert data["truncation_reasons"] == ["offset", "session_limit"] and data["next_offset"] == 2
    data, sessions, notes, plans = part(offset=2, limit=1)
    assert (sessions, notes, plans) == ([third], [], [])
    assert data["truncation_reasons"] == ["offset"] and data["next_offset"] is None

    # The session cap alone no longer hides the tail of a long archive.
    monkeypatch.setattr(learner_history_export, "MAX_SESSIONS", 2)
    data, sessions, notes, plans = part()
    assert (sessions, notes, plans) == ([first, second], [note], [plan])
    assert data["truncation_reasons"] == ["session_limit"] and data["next_offset"] == 2
    assert part(offset=2)[1] == [third]
    monkeypatch.undo()

    data, sessions, notes, plans = part(**{"from": "2026-02-10", "to": "2026-04-10"})
    assert (sessions, notes, plans) == ([second], [note], [plan])
    assert data["truncated"] is True and data["truncation_reasons"] == ["date_filter"]
    assert part(**{"from": "2026-01-01", "to": "2026-12-31", "limit": 2})[0]["next_offset"] == 2
    for params in ({"from": "2026-05-01", "to": "2026-04-01"}, {"limit": 0}, {"offset": -1},
                   {"limit": 101}, {"from": "вчера"}):
        assert _export(client, headers, format="json", **params).status_code == 422, params
    markdown = _export(client, headers, format="md", limit=1)
    assert "Выгрузка сокращена" in markdown.text and "offset=1" in markdown.text
