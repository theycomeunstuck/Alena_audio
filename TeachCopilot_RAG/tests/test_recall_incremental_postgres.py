"""Incremental archive search against the disposable PostgreSQL fixture."""
from uuid import uuid4

from psycopg2.extras import Json

from local_app.conversation_retrieval import CHUNK_RECIPE
from local_app.unified_memory_recall import recall_own_conversation
from scripts.bench_recall import HashRuntime


def _session(store, learner, actor):
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.learners(learner_id,pseudonym,grade,card)
                       VALUES (%s,'Synthetic',5,%s) ON CONFLICT DO NOTHING""",
                    (learner, Json({"learner_id": learner})))
    return store.create_learning_session(learner, actor, "science.synthetic")["id"]


def _snapshot(store):
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT learner_id,actor_id,session_id,chunk_key,text,
                              xmin::text AS row_version,embedding IS NOT NULL AS embedded
                       FROM teachcopilot.unified_conversation_chunks
                       WHERE chunk_recipe=%s ORDER BY learner_id,chunk_key""", (CHUNK_RECIPE,))
        return cur.fetchall()


def test_recall_reindexes_only_changed_sessions_and_removes_superseded_chunks(disposable_store, monkeypatch):
    store = disposable_store
    learner, other = "incremental-recall", "incremental-recall-other"
    actor = store.create_account(uuid4().hex + "@synthetic.test", "Synthetic", "unused", "student")["id"]
    teacher = store.create_account(uuid4().hex + "@synthetic.test", "Synthetic", "unused", "teacher")["id"]
    runtime = HashRuntime()
    target_session, tail_session, other_session = [_session(store, owner, actor)
                                                   for owner in (learner, learner, other)]

    def add(owner, session, key, text):
        source = store.reserve_chat_message(session, owner, key, text, actor)
        store.complete_chat_message(session, key, {"choices": [{"message": {"content": "Записано."}}]})
        return source["source_id"]

    def recall(owner, query, **kwargs):
        return recall_own_conversation(store, runtime, owner, actor, query, **kwargs)

    target = add(learner, target_session, "target", "Метеорит называется Бирюза.")
    add(learner, tail_session, "tail", "Ярис в тетради означал звезду.")
    add(other, other_session, "other", "Метеорит называется Янтарь.")
    store.complete_learning_session(target_session, learner, actor)
    recall(other, "Янтарь")
    assert target in recall(learner, "Бирюза")["source_ids"]
    initial = _snapshot(store)

    upserted = []
    upsert = store.upsert_conversation_chunks

    def count_upsert(*args, **kwargs):
        upserted.append(args[2])
        return upsert(*args, **kwargs)

    monkeypatch.setattr(store, "upsert_conversation_chunks", count_upsert)
    assert target in recall(learner, "Бирюза")["source_ids"]
    assert upserted == []
    assert _snapshot(store) == initial

    new = add(learner, tail_session, "new", "Лабораторный кристалл называется Берилл.")
    assert new in recall(learner, "Берилл")["source_ids"]
    after_append = _snapshot(store)
    assert [row for row in after_append if row["session_id"] != tail_session] == [
        row for row in initial if row["session_id"] != tail_session]
    stale = {row["chunk_key"] for row in after_append if row["session_id"] == target_session}

    correction_text = "Метеорит называется Малахит."
    store.correct_memory_source(
        learner, target, correction_text, teacher, expected_revision=store.get_revision(learner),
        expected_source_revision=store.get_learner_source_revision(learner),
        client_correction_id="incremental-correction",
    )
    result = recall(learner, "Малахит", session_id=target_session)
    quote = next(row for row in result["sources"] if row["source_id"] == target)
    assert quote["text"] == "Метеорит называется Бирюза."
    assert quote["correction"] == {"author_role": "teacher", "text": correction_text}
    final = _snapshot(store)
    assert stale.isdisjoint(row["chunk_key"] for row in final)
    assert [row for row in final if row["session_id"] != target_session] == [
        row for row in after_append if row["session_id"] != target_session]
    replaced = [row for row in final if row["session_id"] == target_session]
    assert any("Малахит" in row["text"] and row["embedded"] for row in replaced)
    assert all("Бирюза" not in row["text"] for row in replaced)


def test_recall_reuses_partial_session_without_ranking_excluded_turn(disposable_store, monkeypatch):
    store = disposable_store
    learner = "incremental-recall-partial"
    actor = store.create_account(uuid4().hex + "@synthetic.test", "Synthetic", "unused", "student")["id"]
    session = _session(store, learner, actor)
    runtime = HashRuntime()
    historical, reply = str(uuid4()), str(uuid4())
    with store._connect() as conn, conn.cursor() as cur:
        for source_id, role, content in (
            (historical, "student", "Сокол нёс синее знамя."), (reply, "assistant", "Да, это был Сокол."),
        ):
            cur.execute("""INSERT INTO teachcopilot.memory_sources
                           (id,learner_id,topic_id,learning_session_id,actor_id,author_role,content,created_at)
                           VALUES (%s,%s,'science.synthetic',%s,%s,%s,%s,'2025-01-02 12:00:00+00')""",
                        (source_id, learner, session, actor, role, content))
        cur.execute("""INSERT INTO teachcopilot.learning_messages
                       (learning_session_id,learner_id,client_message_id,source_id,assistant_source_id,
                        content_hash,status,completed_at)
                       VALUES (%s,%s,'old',%s,%s,'synthetic','completed','2025-01-02 12:00:00+00')""",
                    (session, learner, historical, reply))
    excluded = store.reserve_chat_message(session, learner, "current", "Сокол нёс красное знамя.", actor)

    def scoped_recall(**kwargs):
        return recall_own_conversation(store, runtime, learner, actor, "Сокол", **kwargs)

    def assert_restricted(result):
        assert historical in result["source_ids"]
        assert excluded["source_id"] not in result["retrieved_source_ids"]

    assert excluded["source_id"] in scoped_recall()["retrieved_source_ids"]
    assert_restricted(scoped_recall(exclude_source_id=excluded["source_id"]))
    partial_rows = _snapshot(store)

    def no_upsert(*args, **kwargs):
        raise AssertionError("an unchanged archive and restricted view must reuse the index")

    monkeypatch.setattr(store, "upsert_conversation_chunks", no_upsert)
    assert_restricted(scoped_recall(exclude_source_id=excluded["source_id"]))
    assert_restricted(scoped_recall(time_filter={"from": "2025-01-01", "through": "2025-01-03"}))
    assert excluded["source_id"] in scoped_recall()["retrieved_source_ids"]
    assert _snapshot(store) == partial_rows
