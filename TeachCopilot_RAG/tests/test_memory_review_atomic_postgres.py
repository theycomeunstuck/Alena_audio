"""Teacher review of derived memory is compare-and-set and keeps its evidence."""
import json
import threading
import time
from uuid import uuid4

from fastapi.testclient import TestClient

from local_app import unified_memory_store
from local_app.api import create_app
from local_app.auth import hash_password
from local_app.unified_memory_processing import EXTRACT_PROMPT
from tests.test_learner_history_export import _headers
from tests.test_unified_memory_postgres import (
    FakeRuntime, LEARNER, TOPIC, RecordingModelCall, accounts, build_service,
    seeded_completed_session, unified_store,
)


def _pending(store, accounts):
    """Two proposed personal changes and one pending academic candidate."""
    session_id = seeded_completed_session(store, accounts)
    changes = [store.append_personal_change(
        LEARNER, category="interest", operation="add", value=value, scope="durable",
        status="proposed", session_id=session_id) for value in ("пазлы", "космос")]
    candidate = store.insert_academic_candidate(
        LEARNER, category="error_pattern", session_id=session_id,
        proposed_value={"error_tag": "складывает знаменатели", "topic_id": TOPIC})
    return session_id, [str(row["id"]) for row in changes], str(candidate["id"])


def _client(store):
    return TestClient(create_app(store=store, runtime=FakeRuntime()))


def _listing(client, headers):
    response = client.get(f"/learners/{LEARNER}/memory-changes", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _review(client, headers, revision, *actions):
    return client.post(f"/learners/{LEARNER}/memory-changes/review", headers=headers, json={
        "expected_revision": revision, "request_id": uuid4().hex,
        "actions": [{"id": item, "action": action} for item, action in actions]})


def _statuses(listing):
    return {item.get("change_id") or item.get("candidate_id"): item["status"]
            for item in listing["items"]}


def _canonical_writes(store):
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT
            (SELECT count(*) FROM teachcopilot.memory_sources WHERE source_key LIKE 'unified-candidate:%%') AS notes,
            (SELECT count(*) FROM teachcopilot.memory_jobs) AS jobs""")
        return dict(cur.fetchone())


def test_a_failing_action_rolls_back_the_whole_review(unified_store, accounts):
    store = unified_store
    _, (one, two), candidate = _pending(store, accounts)
    client = _client(store)
    headers = _headers(client, accounts.teacher, accounts.password)
    before, writes = _listing(client, headers), _canonical_writes(store)

    for bad, status in (((str(uuid4()), "accept"), 404), ((two, "revert"), 422)):
        response = _review(client, headers, before["revision"], (one, "accept"), (candidate, "accept"), bad)
        assert response.status_code == status, response.text
        assert _listing(client, headers) == before
        assert _canonical_writes(store) == writes

    response = _review(client, headers, before["revision"],
                       (one, "accept"), (candidate, "accept"), (two, "reject"))
    assert response.status_code == 200, response.text
    assert response.json()["applied"] == 3
    assert response.json()["revision"] == before["revision"] + 1
    after = _listing(client, headers)
    assert after["revision"] == before["revision"] + 1
    assert _statuses(after) == {one: "applied", two: "rejected", candidate: "accepted"}
    assert _canonical_writes(store) == {"notes": writes["notes"] + 1, "jobs": writes["jobs"] + 1}
    # An already decided row is a no-op and leaves the revision alone.
    repeat = _review(client, headers, after["revision"], (one, "accept"))
    assert repeat.status_code == 200 and repeat.json()["applied"] == 0
    assert repeat.json()["revision"] == after["revision"]


def test_two_reviews_of_one_revision_cannot_both_commit(unified_store, accounts):
    store = unified_store
    _, (one, two), _ = _pending(store, accounts)
    colleague = store.create_account("unified-colleague@synthetic.test", "Colleague",
                                     hash_password(accounts.password), "teacher")
    store.assign_learner(colleague["id"], LEARNER)
    clients = [_client(store), _client(store)]
    headers = [_headers(client, account, accounts.password)
               for client, account in zip(clients, (accounts.teacher, colleague))]
    revision = _listing(clients[0], headers[0])["revision"]
    responses = [None, None]

    def review(index, change):
        responses[index] = _review(clients[index], headers[index], revision, (change, "accept"))

    def blocked():
        with store._connect() as conn, conn.cursor() as cur:
            cur.execute("""SELECT count(*) AS n FROM pg_stat_activity
                WHERE datname=current_database() AND wait_event_type='Lock'""")
            return cur.fetchone()["n"]

    threads = [threading.Thread(target=review, args=pair) for pair in enumerate((one, two))]
    with store._connect() as conn, conn.cursor() as cur:
        # Hold the learner row so that both reviews have started before either commits.
        cur.execute("SELECT 1 FROM teachcopilot.learners WHERE learner_id=%s FOR UPDATE", (LEARNER,))
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 20
        while blocked() < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        waiting = blocked()
    for thread in threads:
        thread.join(30)
    assert waiting == 2
    assert sorted(response.status_code for response in responses) == [200, 409], [
        response.text for response in responses]
    listing = _listing(clients[0], headers[0])
    assert listing["revision"] == revision + 1
    assert sorted(_statuses(listing)[item] for item in (one, two)) == ["applied", "proposed"]


def test_change_list_takes_items_and_revision_from_one_snapshot(unified_store, accounts, monkeypatch):
    store = unified_store
    session_id, _, _ = _pending(store, accounts)
    service = build_service(store, accounts)
    before = store.get_unified_changes_revision(LEARNER)
    original = unified_memory_store._row
    concurrent = []

    def interleave(row):
        if not concurrent and "proposed_value" in row:
            concurrent.append(None)
            concurrent[0] = store.insert_academic_candidate(
                LEARNER, category="learning_goal", session_id=session_id,
                proposed_value={"goal": "цель во время чтения", "topic_id": TOPIC})
        return original(row)

    monkeypatch.setattr(unified_memory_store, "_row", interleave)
    listing = service.list_changes(LEARNER, accounts.teacher["id"])
    monkeypatch.undo()
    assert concurrent and store.get_unified_changes_revision(LEARNER) == before + 1
    assert str(concurrent[0]["id"]) not in _statuses(listing)
    assert listing["revision"] == before


class ObservationModelCall(RecordingModelCall):
    """Adds an ordinary observation and a goal, each with one literal quote."""

    QUOTES = {"knowledge_observation": "путаю числитель и знаменатель",
              "learning_goal": "люблю про него задачи"}

    def __call__(self, messages, purpose, schema):
        raw = super().__call__(messages, purpose, schema)
        if purpose != EXTRACT_PROMPT:
            return raw
        data = json.loads(raw)
        payload = json.loads(messages[-1]["content"])
        for source in payload["chunk_sources_untrusted"]:
            if source["author_role"] == "student" and "У меня есть хомяк" in source["text"]:
                for category, field in (("knowledge_observation", "note"), ("learning_goal", "goal")):
                    data["candidates"].append({
                        "category": category, "source_id": source["source_id"],
                        "proposed_value": {field: f"гипотеза {category}", "topic_id": TOPIC},
                        "evidence_text": self.QUOTES[category]})
        return json.dumps(data, ensure_ascii=False)


def test_every_reviewable_record_keeps_its_verified_quote(unified_store, accounts):
    store = unified_store
    teacher = accounts.teacher["id"]
    service = build_service(store, accounts, model_call=ObservationModelCall())
    session_id = seeded_completed_session(store, accounts)
    service.process_session(LEARNER, teacher, session_id, request_id="quotes")
    items = service.list_changes(LEARNER, teacher)["items"]
    quotes = {item["category"]: [ref.get("text") for ref in item["source_refs"]] for item in items}
    assert quotes == {
        "interest": ["У меня есть хомяк"],
        "error_pattern": ["путаю числитель и знаменатель", "Всё ещё путаю числитель и знаменатель."],
        "knowledge_observation": [ObservationModelCall.QUOTES["knowledge_observation"]],
        "learning_goal": [ObservationModelCall.QUOTES["learning_goal"]],
    }
    assert all(ref["author_role"] == "student" and ref["session_id"] == session_id
               for item in items for ref in item["source_refs"])

    # Review evidence must not enlarge the memory that reaches prompts.
    service.review_changes(
        LEARNER, teacher, request_id="accept-all",
        expected_revision=store.get_unified_changes_revision(LEARNER),
        actions=[{"id": item.get("candidate_id") or item["change_id"], "action": "accept"}
                 for item in items if "accept" in item["eligible_actions"]])
    fast = service.fast_memory(LEARNER, teacher)
    quoted = [fact for section in (fast["personal"]["interests"], fast["learning"]["confirmed_observations"],
                                   fast["learning"]["goals"])
              for fact in section if any("text" in ref for ref in fact["source_refs"])]
    assert quoted == []
    error = next(fact for fact in fast["learning"]["errors"]
                 if fact.get("origin") == "teacher_accepted_candidate")
    assert [ref["text"] for ref in error["source_refs"] if "text" in ref] == quotes["error_pattern"]
