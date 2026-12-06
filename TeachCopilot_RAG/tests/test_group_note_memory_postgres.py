"""A teacher note written for several learners stays out of personal archives."""
import json

import pytest
from fastapi.testclient import TestClient
from psycopg2 import sql

from local_app.api import create_app
from tests.test_learner_history_export import _headers
from tests.test_unified_memory_postgres import (
    LEARNER, OTHER_LEARNER, FakeRuntime, accounts, unified_store,
)

SECRET = "Ника тяжело переживает переезд семьи"
NOTE = f"Разобрали дроби в паре. {SECRET}."


class NoteRuntime(FakeRuntime):
    """The card model returns a change for exactly the listed learners."""

    def __init__(self, changed):
        super().__init__()
        self.changed = changed

    def complete(self, prompt, system_prompt=""):
        return json.dumps({"learners": [{"learner_id": learner, "new_interests": ["пазлы"]}
                                        for learner in self.changed]}, ensure_ascii=False)


def rows_containing(store, text):
    found = {}
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT table_schema,table_name FROM information_schema.tables
            WHERE table_type='BASE TABLE' AND table_schema NOT IN ('pg_catalog','information_schema')""")
        for row in cur.fetchall():
            table = sql.Identifier(row["table_schema"], row["table_name"])
            cur.execute(sql.SQL("SELECT count(*) AS n FROM {} t WHERE strpos(t::text,%s)>0").format(table),
                        (text,))
            count = cur.fetchone()["n"]
            if count:
                found[row["table_name"]] = count
    return found


def preview(client, headers, learners):
    response = client.post("/learner/update", headers=headers,
                           json={"notes": NOTE, "learner_ids": learners, "apply": False})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("changed", [[LEARNER, OTHER_LEARNER], [OTHER_LEARNER], [LEARNER]])
@pytest.mark.parametrize("route", ["confirm", "apply"])
def test_note_for_several_learners_reaches_no_personal_archive(unified_store, accounts, changed, route):
    store = unified_store
    client = TestClient(create_app(store=store, runtime=NoteRuntime(changed)))
    headers = _headers(client, accounts.teacher, accounts.password)
    learners = [LEARNER, OTHER_LEARNER]

    data = preview(client, headers, learners)
    assert [update["learner_id"] for update in data["updates"]] == changed
    assert all(update["memory_records"] == [] for update in data["updates"])
    assert data["personal_archive"]["written"] is False
    assert data["personal_archive"]["reason"] == "group_note"
    assert data["personal_archive"]["message"]
    assert rows_containing(store, SECRET) == {}

    if route == "confirm":
        response = client.post(f"/lessons/proposals/{data['proposal_id']}/confirm", headers=headers)
    else:
        # The apply form names the learners whose cards the proposal changes.
        response = client.post("/learner/update", headers=headers, json={
            "notes": NOTE, "learner_ids": changed, "apply": True, "proposal_id": data["proposal_id"]})
    assert response.status_code == 200, response.text
    assert response.json()["personal_archive"]["written"] is False
    for learner in changed:
        assert "пазлы" in store.get_card(learner)["interests"]
    for learner in learners:
        assert store.get_learner_memory(learner)["sources"] == []
    assert rows_containing(store, SECRET) == {}
    store.erase_learner_memory(LEARNER, accounts.teacher["id"], confirm_learner_id=LEARNER)
    assert rows_containing(store, SECRET) == {}


def test_note_for_one_learner_is_archived_as_before(unified_store, accounts):
    store = unified_store
    client = TestClient(create_app(store=store, runtime=NoteRuntime([LEARNER])))
    headers = _headers(client, accounts.teacher, accounts.password)
    data = preview(client, headers, [LEARNER])
    record, = data["updates"][0]["memory_records"]
    assert record["text"] == NOTE and record["group_note"] is False
    assert "personal_archive" not in data
    response = client.post(f"/lessons/proposals/{data['proposal_id']}/confirm", headers=headers)
    assert response.status_code == 200, response.text
    assert "personal_archive" not in response.json()
    source, = store.get_learner_memory(LEARNER)["sources"]
    assert source["content"] == NOTE


def test_confirming_an_older_group_proposal_does_not_archive_it(unified_store, accounts):
    """A pending proposal created before this rule still carries per-learner copies."""
    store = unified_store
    teacher = accounts.teacher["id"]
    learners = [LEARNER, OTHER_LEARNER]
    store.create_proposal(
        proposal_id="older-group", actor_id=teacher,
        base_revisions={learner: store.get_revision(learner) for learner in learners},
        proposed_cards={learner: store.get_card(learner) for learner in learners},
        metadata={"notes": NOTE, "learner_ids": learners, "memory_sources": {
            learner: {"topic_id": "general", "text": NOTE, "group_note": True} for learner in learners}})
    store.confirm_proposal("older-group", actor_id=teacher)
    for learner in learners:
        assert store.get_learner_memory(learner)["sources"] == []
