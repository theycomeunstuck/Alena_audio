"""Fence publication of memory computed from a previously read learner snapshot."""
from collections.abc import Mapping
from contextlib import contextmanager


class MemoryErasedDuringProcessing(Exception):
    def __init__(self):
        super().__init__("erased_during_processing")


def cancelled_by_erase():
    return {"status": "cancelled", "reason": "erased_during_processing"}


def read_epoch(cursor, learner_id, *, lock=False, update=False):
    query = "SELECT memory_erase_epoch FROM teachcopilot.learners WHERE learner_id=%s"
    if lock:
        query += " FOR UPDATE" if update else " FOR SHARE"
    cursor.execute(query, (learner_id,))
    row = cursor.fetchone()
    if row is None:
        raise MemoryErasedDuringProcessing()
    return row["memory_erase_epoch"] if isinstance(row, Mapping) else row[0]


def require_epoch(cursor, learner_id, epoch, *, update=False):
    if epoch is not None and read_epoch(cursor, learner_id, lock=True, update=update) != epoch:
        raise MemoryErasedDuringProcessing()


def capture_epoch(store, learner_id):
    reader = getattr(store, "get_memory_erase_epoch", None)
    return reader(learner_id) if callable(reader) else None


@contextmanager
def memory_publication(store, learner_id, epoch, *, update=False):
    if epoch is None:
        yield
        return
    with store._connect() as conn, conn.cursor() as cur:
        require_epoch(cur, learner_id, epoch, update=update)
        yield
