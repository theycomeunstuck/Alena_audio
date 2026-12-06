"""Retry external erasures using opaque keys recorded with the PostgreSQL deletion."""
from pathlib import Path

from .chat_response_journal import ChatResponseJournal
from .memory_response_journal import MemoryResponseJournal, ResponseJournalError, database_fingerprint
from .personal_graph_index import purge_graph_group_ids


_PENDING = ("pending", "failed", "not_found")
_PENDING_SQL = """(memory_status IN ('pending','failed','not_found') OR chat_status IN ('pending','failed','not_found')
    OR graph_status IN ('pending','failed'))"""


def journal_path_for_erasure(configured, default):
    """Remember an absolute path without making the PostgreSQL purge depend on it."""
    try:
        path = str(default() if configured is None else configured)
    except ResponseJournalError:
        return ""
    try:
        return str(Path(path).resolve()) if path.strip() else ""
    except (OSError, ValueError):
        return path


def _purge_journal(journal_path, counts, purge):
    try:
        if not journal_path:
            return {"status": "failed"}
        Path(journal_path).stat()
        return {"status": "purged", **purge()}
    except FileNotFoundError:
        return {"status": "not_found", **dict.fromkeys(counts, 0)}
    except (ResponseJournalError, OSError, ValueError):
        return {"status": "failed"}


def _purge_request(store, settings, request_id):
    """Serialize retry attempts per request, independently of learner operations."""
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM teachcopilot.memory_erase_requests WHERE id=%s FOR UPDATE", (request_id,))
        row = cur.fetchone()
        results = {}
        jobs, groups = row["memory_job_ids"], row["graph_group_ids"]
        memory_status, chat_status, graph_status = row["memory_status"], row["chat_status"], row["graph_status"]
        if chat_status in _PENDING:
            chat = results["chat_journal"] = _purge_journal(row["chat_journal_path"],
                ("requests", "calls", "outcomes"), lambda: ChatResponseJournal(
                    row["chat_journal_path"], database_fingerprint(store.dsn))
                    .purge_learner(row["learner_id"], through=row["created_at"]))
            chat_status = chat["status"]
        if memory_status in _PENDING:
            memory = (_purge_journal(row["memory_journal_path"], ("calls", "outcomes"),
                lambda: MemoryResponseJournal(row["memory_journal_path"], database_fingerprint(store.dsn))
                    .purge_jobs(jobs))
                if jobs else {"status": "no_known_jobs", "calls": 0, "outcomes": 0})
            results["memory_journal"] = memory
            memory_status = memory["status"]
            if memory_status == "failed":
                memory["failed_job_ids"] = jobs
            if memory_status not in _PENDING:
                jobs = []
        if graph_status in _PENDING:
            graph = results["neo4j"] = purge_graph_group_ids(settings, groups)
            graph_status = graph["status"]
            groups = graph["failed_group_ids"]

        cur.execute("""UPDATE teachcopilot.memory_erase_requests SET memory_job_ids=%s, graph_group_ids=%s,
            memory_status=%s,chat_status=%s,graph_status=%s WHERE id=%s""",
            (jobs, groups, memory_status, chat_status, graph_status, request_id))
    return results


def retry_memory_erasure(store, settings, learner_id=None):
    """Retry each pending component once, preserving partial graph progress."""
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute(f"""SELECT id FROM teachcopilot.memory_erase_requests WHERE {_PENDING_SQL}
            AND (%s IS NULL OR learner_id=%s) ORDER BY created_at,id""", (learner_id, learner_id))
        request_ids = [row["id"] for row in cur.fetchall()]

    combined = {
        "chat_journal": {"status": "no_pending", "requests": 0, "calls": 0, "outcomes": 0},
        "memory_journal": {"status": "no_known_jobs", "calls": 0, "outcomes": 0},
        "neo4j": {"status": "no_groups", "groups": 0, "failed_group_ids": []},
    }
    priority = {"no_pending": 0, "no_known_jobs": 0, "no_groups": 0,
                "purged": 1, "not_found": 2, "failed": 3}
    for request_id in request_ids:
        for component, result in _purge_request(store, settings, request_id).items():
            output = combined[component]
            if priority[result["status"]] >= priority[output["status"]]:
                output["status"] = result["status"]
            for key, value in result.items():
                if isinstance(value, int):
                    output[key] += value
                elif isinstance(value, list):
                    output[key] = sorted(set(output.get(key, []) + value))
    combined["memory_journal"]["scope"] = "database_identity and known PostgreSQL job_id; no learner_id in this journal"
    return combined


def retry_late_graph_group(store, settings, learner_id, group_id):
    """Make a second purge durable if an ingest crossed the erase boundary."""
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""UPDATE teachcopilot.memory_erase_requests
            SET graph_group_ids=array_append(array_remove(graph_group_ids,%s),%s), graph_status='pending'
            WHERE id=(SELECT id FROM teachcopilot.memory_erase_requests WHERE learner_id=%s
                ORDER BY created_at DESC,id DESC LIMIT 1) RETURNING id""", (group_id, group_id, learner_id))
        row = cur.fetchone()
    if row:
        _purge_request(store, settings, row["id"])
    else:
        purge_graph_group_ids(settings, [group_id])
