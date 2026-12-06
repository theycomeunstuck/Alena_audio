"""Facts about a child stay true across processing, review and corrections (F4).

Disposable PostgreSQL and recording models only.
"""
import json
from uuid import uuid4

import pytest

from local_app.config import Settings
from local_app.unified_memory_processing import EXTRACT_PROMPT

from tests.test_unified_memory_postgres import (  # noqa: F401 - pytest fixtures
    accounts,
    unified_store,
)
from tests.test_unified_memory_postgres import (
    LEARNER,
    TOPIC,
    FakeRuntime,
    RecordingModelCall,
    build_service,
    exchange,
    new_session,
)

OLD = "подробное объяснение"
NEW = "короткие подсказки"


class ScriptedModelCall(RecordingModelCall):
    """Returns the scripted changes for the student utterance found in the chunk."""

    model_identity_static = "recording-gemma@sha256:" + "f" * 64

    def __init__(self, script):
        super().__init__()
        self.script = script

    def __call__(self, messages, purpose, schema):
        if purpose != EXTRACT_PROMPT:
            return super().__call__(messages, purpose, schema)
        payload = json.loads(messages[-1]["content"])
        changes = []
        for span in payload["chunk_sources_untrusted"]:
            if span["author_role"] != "student":
                continue
            for text, drafts in self.script.items():
                if text in span["text"]:
                    changes.extend({"category": category, "operation": operation, "value": value,
                                    "scope": "durable", "explicit_durable": True,
                                    "source_id": span["source_id"], "evidence_text": text}
                                   for category, operation, value in drafts)
        return json.dumps({"changes": changes, "candidates": []}, ensure_ascii=False)


def session_with(store, accounts, text):
    session_id = new_session(store, accounts)
    exchange(store, accounts, session_id, "m-1", text, "Хорошо.")
    store.complete_learning_session(session_id, LEARNER, accounts.student["id"])
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM teachcopilot.memory_jobs WHERE kind='memory_update' AND learner_id=%s",
                    (LEARNER,))
    return session_id


def process(store, accounts, script, session_id, request_id):
    service = build_service(store, accounts, model_call=ScriptedModelCall(script))
    return service, service.process_session(LEARNER, accounts.teacher["id"], session_id,
                                            request_id=request_id)


def stated_preferences(service, accounts):
    fast = service.fast_memory(LEARNER, accounts.teacher["id"])
    return [item["value"] for item in fast["personal"]["preferences"]
            if item["origin"] == "conversation"]


def interests(service, accounts):
    fast = service.fast_memory(LEARNER, accounts.teacher["id"])
    return [item["value"] for item in fast["personal"]["interests"]
            if item["origin"] == "conversation"]


def review_item(service, accounts, item_id):
    listing = service.list_changes(LEARNER, accounts.teacher["id"])
    item = next(item for item in listing["items"]
                if item.get("change_id", item.get("candidate_id")) == str(item_id))
    return listing, item


def decide(service, accounts, item_id, verb, request_id):
    listing = service.list_changes(LEARNER, accounts.teacher["id"])
    return service.review_changes(
        LEARNER, accounts.teacher["id"], expected_revision=listing["revision"],
        request_id=request_id, actions=[{"id": str(item_id), "action": verb}])


def correct(store, accounts, source_id, text, key):
    return store.correct_memory_source(
        LEARNER, source_id, text, accounts.teacher["id"],
        expected_revision=store.get_revision(LEARNER),
        expected_source_revision=store.get_learner_source_revision(LEARNER),
        client_correction_id=key)["source"]["id"]


def student_source(store, session_id):
    return next(source["source_id"] for source in
                store.unified_session_snapshot(LEARNER, session_id)["sources"]
                if source["author_role"] == "student")


@pytest.mark.parametrize("flag,expected", [(None, "applied"), ("1", "applied"), ("0", "proposed")])
def test_auto_apply_facts_setting_controls_published_personal_changes(
        unified_store, accounts, monkeypatch, flag, expected):
    if flag is None:
        monkeypatch.delenv("LOCAL_AUTO_APPLY_FACTS", raising=False)
    else:
        monkeypatch.setenv("LOCAL_AUTO_APPLY_FACTS", flag)
    monkeypatch.setenv("DATABASE_URL", unified_store.dsn)
    runtime = FakeRuntime()
    runtime.settings = Settings.from_env()
    text = "Мне очень нравится хоккей."
    model = ScriptedModelCall({text: [("interest", "add", "хоккей")]})
    service = build_service(unified_store, accounts, runtime=runtime, model_call=model)
    session_id = session_with(unified_store, accounts, text)
    result = service.process_session(LEARNER, accounts.teacher["id"], session_id, request_id="auto-apply")

    changes = result["personal_changes"]
    assert [(item["value"], item["status"]) for item in changes] == [("хоккей", expected)]
    assert interests(service, accounts) == (["хоккей"] if expected == "applied" else [])
    if expected == "proposed":
        decide(service, accounts, changes[0]["change_id"], "accept", "teacher-accept")
        assert interests(service, accounts) == ["хоккей"]


# ------------------------------------------------------------------ M5
def saved_old_preference(store, accounts):
    first = "Мне нравится подробное объяснение."
    script = {first: [("preference", "add", OLD)]}
    service, _ = process(store, accounts, script, session_with(store, accounts, first), "first")
    assert stated_preferences(service, accounts) == [OLD]


def test_auto_replacement_pair_is_applied_and_reverted_as_one(unified_store, accounts):
    saved_old_preference(unified_store, accounts)
    text = "Теперь мне больше нравятся короткие подсказки."
    script = {text: [("preference", "remove", OLD), ("preference", "add", NEW)]}
    service, result = process(unified_store, accounts, script,
                              session_with(unified_store, accounts, text), "second")
    changes = result["personal_changes"]
    assert sorted((item["operation"], item["status"]) for item in changes) == [
        ("add", "applied"), ("remove", "applied")]
    assert len({item["replacement_id"] for item in changes}) == 1
    assert stated_preferences(service, accounts) == [NEW]

    added = next(item for item in changes if item["operation"] == "add")
    revision = unified_store.get_unified_changes_revision(LEARNER)
    with pytest.raises(LookupError):
        service.review_changes(
            LEARNER, accounts.teacher["id"], expected_revision=revision, request_id="failed-undo",
            actions=[{"id": added["change_id"], "action": "revert"},
                     {"id": str(uuid4()), "action": "accept"}])
    assert unified_store.get_unified_changes_revision(LEARNER) == revision
    assert stated_preferences(service, accounts) == [NEW]

    outcome = decide(service, accounts, added["change_id"], "revert", "undo")
    assert outcome["applied"] == 1
    assert outcome["revision"] == revision + 1
    assert stated_preferences(service, accounts) == [OLD], "both halves are withdrawn together"
    assert sum(row["status"] == "reverted" for row in unified_store.list_personal_changes(LEARNER)) == 2


def test_proposed_replacement_pair_is_decided_as_one(unified_store, accounts):
    saved_old_preference(unified_store, accounts)
    text = "Сегодня мне нравятся короткие подсказки."
    script = {text: [("preference", "remove", OLD), ("preference", "add", NEW)]}
    service, result = process(unified_store, accounts, script,
                              session_with(unified_store, accounts, text), "second")
    changes = result["personal_changes"]
    assert {item["status"] for item in changes} == {"proposed"}
    assert stated_preferences(service, accounts) == [OLD]

    removal = next(item for item in changes if item["operation"] == "remove")
    revision = unified_store.get_unified_changes_revision(LEARNER)
    outcome = decide(service, accounts, removal["change_id"], "accept", "yes")
    assert outcome["applied"] == 1
    assert outcome["revision"] == revision + 1
    assert stated_preferences(service, accounts) == [NEW]
    listing = service.list_changes(LEARNER, accounts.teacher["id"])
    assert not [item for item in listing["items"] if item["status"] == "proposed"]


def test_update_only_replaces_the_saved_preference(unified_store, accounts):
    saved_old_preference(unified_store, accounts)
    text = "Теперь давай короткие подсказки."
    script = {text: [("preference", "update", NEW)]}
    service, result = process(unified_store, accounts, script,
                              session_with(unified_store, accounts, text), "second")
    assert [item["status"] for item in result["personal_changes"]] == ["applied"]
    assert stated_preferences(service, accounts) == [NEW]
    assert unified_store.project_personal_changes(LEARNER)["preference"] == [NEW]


# ------------------------------------------------------------------ M6
FOOTBALL = "Мне очень нравятся задачи про футбол."
FOOTBALL_SCRIPT = {FOOTBALL: [("interest", "add", "футбол")]}


def test_correction_withdraws_the_fact_until_the_teacher_decides_again(unified_store, accounts):
    session_id = session_with(unified_store, accounts, FOOTBALL)
    service, result = process(unified_store, accounts, FOOTBALL_SCRIPT, session_id, "first")
    change_id = result["personal_changes"][0]["change_id"]
    assert interests(service, accounts) == ["футбол"]
    before = service.list_changes(LEARNER, accounts.teacher["id"])["revision"]

    source = student_source(unified_store, session_id)
    first = correct(unified_store, accounts, source, "Это говорил персонаж, не ученик.", "c-1")
    assert interests(service, accounts) == []
    assert unified_store.project_personal_changes(LEARNER)["interest"] == []
    listing, item = review_item(service, accounts, change_id)
    assert listing["revision"] > before, "an open review list is stale after a correction"
    assert item["needs_review"] is True and item["status"] == "needs_review"
    assert item["eligible_actions"] == ["accept", "revert"]

    # Processing the corrected session never applies from the superseded source.
    service, again = process(unified_store, accounts, FOOTBALL_SCRIPT, session_id, "second")
    assert [entry["status"] for entry in again["personal_changes"]] == ["proposed"]
    assert any(warning["code"] == "superseded_source" for warning in again["warnings"])
    assert interests(service, accounts) == []
    _, proposed = review_item(service, accounts, again["personal_changes"][0]["change_id"])
    assert proposed["status"] == "needs_review"
    assert proposed["eligible_actions"] == ["accept", "reject"]

    assert decide(service, accounts, change_id, "accept", "keep")["applied"] == 1
    assert interests(service, accounts) == ["футбол"]
    _, item = review_item(service, accounts, change_id)
    assert item["status"] == "applied" and not item.get("needs_review")
    assert item["eligible_actions"] == ["revert"]

    # A later correction of the correction asks the teacher once more.
    correct(unified_store, accounts, first, "Уточнение: точно персонаж.", "c-2")
    assert interests(service, accounts) == []
    assert decide(service, accounts, change_id, "revert", "drop")["applied"] == 1
    assert interests(service, accounts) == []
    _, item = review_item(service, accounts, change_id)
    assert not item.get("needs_review")


def test_correction_withdraws_an_accepted_candidate(unified_store, accounts):
    teacher_id = accounts.teacher["id"]
    session_id = session_with(unified_store, accounts, "Я складываю знаменатели у дробей.")
    source = student_source(unified_store, session_id)
    candidate = unified_store.insert_academic_candidate(
        LEARNER, category="error_pattern",
        proposed_value={"topic_id": TOPIC, "error_tag": "складывает знаменатели"},
        source_refs=[{"kind": "conversation_source", "source_id": source}], session_id=session_id)
    service = build_service(unified_store, accounts)

    def errors():
        return [item for item in service.fast_memory(LEARNER, teacher_id)["learning"]["errors"]
                if item["error_tag"] == "складывает знаменатели"]

    assert decide(service, accounts, candidate["id"], "accept", "take")["applied"] == 1
    assert errors()
    correct(unified_store, accounts, source, "Ученик читал чужое решение.", "c-1")
    assert errors() == []
    _, item = review_item(service, accounts, candidate["id"])
    assert item["status"] == "needs_review" and item["needs_review"] is True
    assert item["eligible_actions"] == ["accept", "reject"]

    assert decide(service, accounts, candidate["id"], "accept", "keep")["applied"] == 1
    assert errors()
    with unified_store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT count(*) AS total FROM teachcopilot.memory_sources
            WHERE learner_id=%s AND source_key LIKE 'unified-candidate:%%'""", (LEARNER,))
        assert cur.fetchone()["total"] == 1, "re-confirming writes no second teacher note"

    correct(unified_store, accounts, source, "Всё-таки это было чужое решение.", "c-2")
    assert decide(service, accounts, candidate["id"], "reject", "drop")["applied"] == 1
    assert errors() == []
    _, item = review_item(service, accounts, candidate["id"])
    assert item["status"] == "rejected" and item["eligible_actions"] == []


# ------------------------------------------------------------------ M7
def test_recall_and_snapshot_follow_the_correction_chain(unified_store, accounts):
    original = "Решил 7 примеров из 10 без ошибок."
    session_id = session_with(unified_store, accounts, original)
    target = student_source(unified_store, session_id)
    service = build_service(unified_store, accounts)
    question = "Сколько примеров из 10 я решил без ошибок?"

    def seen():
        recall = service.recall(LEARNER, accounts.student["id"], question)
        quote = next(row for row in json.loads(recall["system_text"])["messages"]
                     if row["text"] == original)
        marked = next(row for row in recall["sources"] if row["source_id"] == target)
        snapshot = {source["source_id"]: source["superseded_by"] for source in
                    unified_store.unified_session_snapshot(LEARNER, session_id)["sources"]}
        return quote["correction"]["text"], marked["superseded_by"], snapshot

    five = correct(unified_store, accounts, target, "Без ошибок решено 5 примеров из 10.", "five")
    assert seen()[:2] == ("Без ошибок решено 5 примеров из 10.", five)

    # A correction of the correction wins over the first one.
    four = correct(unified_store, accounts, five, "Без ошибок решено 4 примера из 10.", "four")
    text, superseded_by, snapshot = seen()
    assert (text, superseded_by) == ("Без ошибок решено 4 примера из 10.", four)
    assert snapshot[target] == four and snapshot[five] == four and snapshot[four] is None

    # A later second correction of the original is the newest word.
    three = correct(unified_store, accounts, target, "Без ошибок решено 3 примера из 10.", "three")
    text, superseded_by, snapshot = seen()
    assert (text, superseded_by) == ("Без ошибок решено 3 примера из 10.", three)
    assert snapshot[target] == three and snapshot[five] == four
