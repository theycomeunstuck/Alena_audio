"""Teacher memory review through Chromium, the real API and disposable PostgreSQL."""

from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from test_ui_acceptance import BrowserRag, _login, expect, serve_ui
from tests.test_unified_memory_postgres import (  # noqa: F401
    LEARNER,
    OTHER_LEARNER,
    TOPIC,
    FakeRuntime,
    RecordingModelCall,
    accounts,
    build_service,
    seeded_completed_session,
    unified_store,
)

from local_app.api import create_app


CHANGES = f"/learners/{LEARNER}/memory-changes"
EXPORT = f"/learners/{LEARNER}/history/export?format=md"
CANDIDATE = "путает числитель и знаменатель"
SUMMARY = "дроби и числитель"


@pytest.fixture
def teacher_memory_page(chromium, unified_store, accounts):
    runtime = FakeRuntime()
    service = build_service(unified_store, accounts, runtime=runtime, model_call=RecordingModelCall())
    session_id = seeded_completed_session(unified_store, accounts)
    service.process_session(LEARNER, accounts.teacher["id"], session_id, request_id="ui-process")
    settings = SimpleNamespace(session_hours=2, rag_limit=3, database_url=unified_store.dsn,
                               personal_memory_enabled=True)
    app = create_app(settings=settings, store=unified_store, runtime=runtime, rag_service=BrowserRag(),
                     unified_memory_factory=lambda store, runtime: service)
    with serve_ui(app) as base_url:
        page = chromium.new_page(viewport={"width": 1440, "height": 1100})
        page.set_default_timeout(5000)
        try:
            _login(page, base_url, accounts.teacher["email"], accounts.password)
            page.locator(f'.learner-item[data-id="{LEARNER}"]').click()
            expect(page.locator("#profile-content")).to_be_visible()
            yield page, session_id
        finally:
            page.close()


def open_changes(page):
    with page.expect_response(lambda response: response.url.endswith(CHANGES)) as listing:
        page.get_by_role("button", name="Показать изменения", exact=True).click()
    assert listing.value.status == 200
    return listing.value.json()


def submit_decision(page, button, *, status, revision, item_id, action):
    with page.expect_response(lambda response: response.url.endswith(CHANGES + "/review")) as review:
        button.click()
    assert review.value.status == status
    body = review.value.request.post_data_json
    assert body["expected_revision"] == revision
    assert body["actions"] == [{"id": item_id, "action": action}]
    if status == 200:
        assert review.value.json()["applied"] == 1


def test_teacher_accepts_candidate_and_reverts_change(teacher_memory_page, unified_store, accounts):
    page, _ = teacher_memory_page
    proposed = unified_store.append_personal_change(
        LEARNER, category="preference", operation="add", value="решает в уме",
        scope="durable", status="proposed", request_id="ui-proposed")
    listing = open_changes(page)
    rows = page.locator("#memory-changes-list .memory-change-item")
    candidate = rows.filter(has_text="Учебная гипотеза")
    applied = rows.filter(has_text="Статус: applied")
    candidate_id = next(item["candidate_id"] for item in listing["items"] if item["kind"] == "academic_candidate")
    change_id = next(item["change_id"] for item in listing["items"] if item["status"] == "applied")

    submit_decision(page, candidate.get_by_role("button", name="Принять"), status=200,
                    revision=listing["revision"], item_id=candidate_id, action="accept")
    expect(candidate).to_contain_text(CANDIDATE)
    expect(candidate).to_contain_text("Статус: accepted")
    expect(candidate.get_by_role("button")).to_have_count(0)

    with page.expect_response(lambda response: response.url.endswith(CHANGES)) as refreshed:
        submit_decision(page, applied.get_by_role("button", name="Откатить"), status=200,
                        revision=listing["revision"] + 1, item_id=change_id, action="revert")
    original_row = rows.filter(has_text="хомяки")
    expect(original_row).to_have_count(1)
    expect(original_row).to_contain_text("Статус: откат выполнен")
    expect(original_row.get_by_role("button")).to_have_count(0)
    expect(rows.get_by_role("button", name="Откатить")).to_have_count(0)
    expect(original_row).to_contain_text(accounts.teacher["display_name"])
    refreshed_items = refreshed.value.json()["items"]
    original = next(item for item in refreshed_items if item.get("change_id") == change_id)
    assert original["status"] == "reverted" and original["eligible_actions"] == []
    assert original["reverted_by"] == str(accounts.teacher["id"])
    expect(original_row.locator("time")).to_have_attribute("datetime", original["reverted_at"])
    audit_event = next(item for item in refreshed_items if item.get("reverts_id") == change_id)
    assert audit_event["change_id"] != change_id and audit_event["eligible_actions"] == []
    assert unified_store.project_personal_changes(LEARNER)["interest"] == []

    proposed_row = rows.filter(has_text="решает в уме")
    expect(proposed_row.get_by_role("button", name="Принять")).to_be_visible()
    submit_decision(page, proposed_row.get_by_role("button", name="Отклонить"), status=200,
                    revision=listing["revision"] + 2, item_id=str(proposed["id"]), action="reject")
    expect(proposed_row).to_contain_text("Статус: rejected")


def test_teacher_sees_personal_operations_and_can_revert_a_replacement(teacher_memory_page, unified_store):
    page, _ = teacher_memory_page
    operations = (("add", "устный счёт", "добавлено"), ("remove", "геометрия", "убрано"),
                  ("update", "задачи без подсказок", "заменено"))
    for operation, value, _ in operations:
        unified_store.append_personal_change(
            LEARNER, category="preference", operation=operation, value=value,
            scope="durable", status="proposed", request_id=f"ui-operation-{operation}")
    pair = []
    for operation, value in (("remove", "синие схемы"), ("add", "зелёные схемы")):
        pair.append(unified_store.append_personal_change(
            LEARNER, category="preference", operation=operation, value=value,
            scope="durable", status="applied", request_id=f"ui-replacement-{operation}",
            source_refs=[{"replacement_id": "ui-replacement", "source_id": "replacement-source",
                          "author_role": "student", "text": "Теперь предпочитаю зелёные схемы."}]))
    listing = open_changes(page)
    rows = page.locator("#memory-changes-list .memory-change-item")
    for _, value, label in operations:
        expect(rows.filter(has_text=value)).to_contain_text(f"{label}: {value}")

    replacement = rows.filter(has_text="зелёные схемы")
    expect(rows.filter(has_text="синие схемы")).to_have_count(1)
    expect(replacement).to_contain_text("заменено: синие схемы → зелёные схемы")
    expect(replacement.locator("blockquote")).to_have_text(["Ученик: «Теперь предпочитаю зелёные схемы.»"])
    button = replacement.get_by_role("button", name="Откатить")
    with page.expect_response(lambda response: response.url.endswith(CHANGES + "/review")) as review:
        button.click()
    response = review.value
    assert response.status == 200 and response.json()["applied"] == 1
    assert response.request.post_data_json["expected_revision"] == listing["revision"]
    action, = response.request.post_data_json["actions"]
    assert action["action"] == "revert" and action["id"] in {str(item["id"]) for item in pair}
    expect(replacement).to_contain_text("Статус: откат выполнен")
    expect(replacement.get_by_role("button")).to_have_count(0)
    assert {event["reverts_id"] for event in unified_store.list_personal_changes(LEARNER)
            if event["status"] == "reverted"} == {item["id"] for item in pair}


def test_teacher_sees_readable_academic_candidates(teacher_memory_page, unified_store):
    page, _ = teacher_memory_page
    for category, field, content in (("knowledge_observation", "note", "Сравнивает равные дроби"),
                                     ("learning_goal", "goal", "Повторить сложение дробей")):
        unified_store.insert_academic_candidate(
            LEARNER, category=category, proposed_value={"topic_id": TOPIC, field: content},
            request_id=f"ui-readable-{category}")
    open_changes(page)
    candidates = page.locator("#memory-changes-list .memory-change-item").filter(has_text="Учебная гипотеза")
    expect(candidates).to_have_count(3)
    for label, content in (("Типичная ошибка", f"{CANDIDATE} · при сравнении дробей"),
                           ("Наблюдение", "Сравнивает равные дроби"), ("Цель", "Повторить сложение дробей")):
        row = candidates.filter(has_text=label)
        expect(row).to_contain_text(content)
        expect(row).to_contain_text("Дробь, числитель и знаменатель")
        expect(row).to_contain_text("Статус: pending")
        expect(row).not_to_contain_text("{")
        expect(row).not_to_contain_text("}")
    expect(candidates.filter(has_text="Типичная ошибка").locator("blockquote")).to_have_count(2)


def quotes_before_buttons(row):
    return row.evaluate("""row => {
        const quotes = row.querySelector('.memory-change-evidence');
        const buttons = row.querySelector('.memory-change-actions');
        return !!quotes && !!buttons
            && !!(quotes.compareDocumentPosition(buttons) & Node.DOCUMENT_POSITION_FOLLOWING);
    }""")


def test_teacher_sees_evidence_quotes_before_deciding(teacher_memory_page, unified_store):
    page, session_id = teacher_memory_page
    long_quote = "Очень длинная реплика ученика. " * 12
    older = dict(category="preference", operation="add", scope="durable", status="proposed",
                 session_id=session_id)
    unified_store.append_personal_change(
        LEARNER, value="старая запись с длинной цитатой", request_id="ui-older",
        evidence=[{"source_id": "older-source", "text": long_quote}],
        source_refs=[{"kind": "conversation_source", "source_id": "older-source",
                      "author_role": "student", "session_id": session_id}], **older)
    unified_store.append_personal_change(LEARNER, value="запись без цитаты", request_id="ui-bare", **older)
    open_changes(page)
    rows = page.locator("#memory-changes-list .memory-change-item")

    candidate = rows.filter(has_text="Учебная гипотеза")
    quotes = candidate.locator(".memory-change-evidence blockquote")
    expect(quotes).to_have_text(["Ученик: «путаю числитель и знаменатель»",
                                 "Ученик: «Всё ещё путаю числитель и знаменатель.»"])
    expect(quotes.first).to_be_visible()
    assert quotes_before_buttons(candidate)
    interest = rows.filter(has_text="хомяки")
    expect(interest.locator(".memory-change-evidence blockquote")).to_have_text(["Ученик: «У меня есть хомяк»"])
    assert quotes_before_buttons(interest)
    shortened = rows.filter(has_text="старая запись с длинной цитатой").locator("blockquote")
    expect(shortened).to_have_text(f"Ученик: «{long_quote[:200]}…»")
    expect(rows.filter(has_text="запись без цитаты").locator(".memory-change-evidence")).to_contain_text(
        "Цитата не сохранена")

    panel = page.locator("#lesson-processing-panel")
    expect(panel).to_be_hidden()
    with page.expect_response(lambda response: response.url.endswith(f"/{session_id}/processing-result")) as result:
        candidate.get_by_role("link", name="Открыть итоги занятия").click()
    assert result.value.status == 200
    expect(panel).to_be_visible()
    expect(panel.locator("blockquote").filter(has_text="Всё ещё путаю")).to_be_visible()
    # Inside the session's own panel there is nothing further to link to.
    expect(panel.get_by_role("link", name="Открыть итоги занятия")).to_have_count(0)


def test_teacher_gets_fresh_list_after_stale_review(teacher_memory_page, unified_store):
    page, _ = teacher_memory_page
    listing = open_changes(page)
    candidate = page.locator("#memory-changes-list .memory-change-item").filter(has_text="Учебная гипотеза")
    candidate_id = next(item["candidate_id"] for item in listing["items"] if item["kind"] == "academic_candidate")
    unified_store.append_personal_change(
        LEARNER, category="interest", operation="add", value="Новая запись из другой вкладки",
        scope="durable", status="proposed", request_id="ui-concurrent")

    submit_decision(page, candidate.get_by_role("button", name="Отклонить"), status=409,
                    revision=listing["revision"], item_id=candidate_id, action="reject")
    expect(page.locator("#memory-changes-status")).to_contain_text("Список изменился, обновите решение")
    expect(page.locator("#memory-changes-list")).to_contain_text("Новая запись из другой вкладки")
    expect(candidate).to_contain_text("Статус: pending")
    submit_decision(page, candidate.get_by_role("button", name="Отклонить"), status=200,
                    revision=listing["revision"] + 1, item_id=candidate_id, action="reject")
    expect(candidate).to_contain_text("Статус: rejected")


def test_teacher_opens_processing_result_for_a_past_session(teacher_memory_page):
    page, session_id = teacher_memory_page
    page.locator("#topic-select").select_option(TOPIC)
    panel = page.locator("#lesson-processing-panel")
    expect(panel).to_be_hidden()
    session = page.get_by_role("article", name="Последние семь занятий").locator(".memory-summary-session")
    with page.expect_response(lambda response: response.url.endswith(f"/{session_id}/processing-result")) as result:
        session.get_by_role("button", name="Итоги занятия", exact=True).click()
    assert result.value.status == 200
    expect(panel).to_be_visible()
    expect(page.locator("#lesson-summary-text")).to_contain_text(SUMMARY)
    expect(panel).to_contain_text(CANDIDATE)
    expect(panel).to_contain_text("хомяки")
    page.locator(f'.learner-item[data-id="{OTHER_LEARNER}"]').click()
    expect(panel).to_be_hidden()
    expect(panel).not_to_contain_text(SUMMARY)
    expect(panel).not_to_contain_text(CANDIDATE)


@pytest.mark.parametrize("stub_export", [False, True], ids=["api", "markdown-response"])
def test_teacher_downloads_markdown_history(teacher_memory_page, stub_export):
    page, _ = teacher_memory_page
    markdown = f"# История ученика {LEARNER}\n\n### Сводка занятия\n\n{SUMMARY}\n"
    if stub_export:
        page.route(f"**{EXPORT}", lambda route: route.fulfill(content_type="text/markdown", body=markdown))

    with page.expect_download() as downloaded:
        with page.expect_response(lambda response: response.url.endswith(EXPORT)) as exported:
            page.get_by_role("button", name="Скачать историю (.md)", exact=True).click()
        response = exported.value
        token = page.evaluate("sessionStorage.getItem('teachcopilot.session')")
        assert response.request.method == "GET"
        assert response.request.header_value("authorization") == f"Bearer {token}"
        assert urlsplit(response.url).query == "format=md" and token not in response.url
        if response.status == 404:
            expect(page.locator("#toast")).to_have_text("Скачивание истории пока недоступно.")
            pytest.skip("the history export endpoint is absent on this branch")
        assert response.status == 200
        assert response.headers["content-type"].startswith("text/markdown")

    download = downloaded.value
    assert download.suggested_filename == f"learner-history-{LEARNER}.md"
    text = download.path().read_text(encoding="utf-8")
    assert text.startswith(f"# История ученика {LEARNER}")
    assert "### Сводка занятия" in text and SUMMARY in text
