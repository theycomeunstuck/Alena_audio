"""Read-only downloads of one learner's archive: sessions, standalone sources and lesson plans."""
from __future__ import annotations

import json
from collections import defaultdict
from html import escape
from zoneinfo import ZoneInfo

from .lesson_agent.summary import summary_sections
from .memory_store import learner_fully_erased
from .session_summaries import summary_scope_fingerprint
from .timezones import DEFAULT_LEARNING_TIMEZONE, validate_timezone
from .unified_memory import TEACHER_ROLES, _candidate_public, _change_public, _iso

MAX_EXPORT_BYTES = 2 * 1024 * 1024
MAX_SESSIONS = 100
MAX_SESSION_ROWS = 2000
TRUNCATION_NOTE = "Выгрузка сокращена. Часть истории или быстрой памяти пропущена."
# Every way an export can leave something out, in the order it is reported.
TRUNCATION_REASONS = {
    "personal_memory_disabled": "память выключена, производные записи не выгружаются",
    "date_filter": "выбран диапазон дат",
    "offset": "пропущены более ранние занятия",
    "session_limit": "ограничено число занятий в одной выгрузке",
    "session_row_limit": "в занятии слишком много записей",
    "note_row_limit": "у отдельной записи слишком много исправлений",
    "fast_memory_size_limit": "быстрая память не поместилась",
    "size_limit": "достигнут предельный размер файла",
    "unapproved_lessons_omitted": "неподтверждённые черновики уроков не выгружаются",
    "records_without_session_omitted": "изменения памяти без занятия не выгружаются",
}
AUTHOR = {"student": "Ученик", "teacher": "Учитель", "assistant": "Ассистент"}


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_iso)


def _bytes(text):
    return len(text.encode("utf-8"))


def _transcript(sources):
    messages = []
    seen = set()
    corrections = defaultdict(list)
    for row in sources:
        message = {key: row[key] for key in ("source_id", "author_role", "text", "corrects_source_id")}
        message["created_at"] = _iso(row["created_at"])
        parent = row["corrects_source_id"]
        if parent in seen:
            corrections[parent].append(message)
        else:
            messages.append(message)
        seen.add(row["source_id"])
    for message in messages:
        ordered = []
        pending = list(reversed(corrections[message["source_id"]]))
        while pending:
            correction = pending.pop()
            ordered.append(correction)
            pending.extend(reversed(corrections[correction["source_id"]]))
        message["corrections"] = ordered
    return messages


def _read_summary(cur, learner_id, session):
    session_id = session["session_id"]
    cur.execute("""SELECT id::text AS summary_id, version_index, text, provisional, created_at
        FROM teachcopilot.unified_summary_versions
        WHERE learner_id=%s AND session_id=%s
        ORDER BY provisional, version_index DESC, id DESC LIMIT 1""", (learner_id, session_id))
    summary = cur.fetchone()
    if summary:
        return {**summary, "kind": "unified", "sections": summary_sections(summary["text"])}

    scopes = [summary_scope_fingerprint(), summary_scope_fingerprint(topic_id=session["topic_id"])]
    cur.execute("""SELECT id::text AS summary_id, payload->>'text' AS text, created_at
        FROM teachcopilot.session_summary_versions
        WHERE learner_id=%s AND learning_session_id=%s AND kind='session'
            AND scope_fingerprint=ANY(%s)
        ORDER BY created_at DESC, id DESC LIMIT 1""", (learner_id, session_id, scopes))
    summary = cur.fetchone()
    return {**summary, "kind": "extractive"} if summary else None


def _topic_title(catalog, topic_id):
    topic = catalog.get(topic_id, {})
    return topic.get("title_ru") or topic.get("title") or topic_id


def _session_history(cur, service, learner_id, session_id, catalog, include_derived):
    cur.execute("""SELECT id::text AS session_id, topic_id, status, session_mode,
            event_timezone, created_at, completed_at FROM teachcopilot.learning_sessions
        WHERE learner_id=%s AND id=%s""", (learner_id, session_id))
    session = cur.fetchone()
    cur.execute("""SELECT lesson.* FROM teachcopilot.unified_lesson_states state
        JOIN teachcopilot.unified_lessons lesson ON lesson.id=state.lesson_id
            AND lesson.learner_id=state.learner_id
        WHERE state.learner_id=%s AND state.learning_session_id=%s""", (learner_id, session_id))
    row = cur.fetchone()
    lesson = ({**service._lesson_public(row, audience="teacher"), "task_catalog": row["task_catalog"]}
              if row else None)
    limit = MAX_SESSION_ROWS + 1
    summary, changes, candidates = None, [], []
    if include_derived:
        summary = _read_summary(cur, learner_id, session)
        cur.execute("""SELECT * FROM teachcopilot.unified_personal_changes
            WHERE learner_id=%s AND session_id=%s ORDER BY event_seq LIMIT %s""",
            (learner_id, session_id, limit))
        changes = cur.fetchall()
        cur.execute("""SELECT * FROM teachcopilot.unified_academic_candidates
            WHERE learner_id=%s AND session_id=%s ORDER BY created_at, id LIMIT %s""",
            (learner_id, session_id, limit))
        candidates = cur.fetchall()
    sources = service.store._unified_session_sources(cur, learner_id, session_id, limit=limit)
    return {
        **session, "topic_title": _topic_title(catalog, session["topic_id"]),
        "transcript": _transcript(sources[:MAX_SESSION_ROWS]),
        "lesson": lesson, "summary": summary,
        "personal_changes": [
            {**_change_public(row), "reverts_id": str(row["reverts_id"]) if row["reverts_id"] else None}
            for row in changes[:MAX_SESSION_ROWS]
        ],
        "academic_candidates": [_candidate_public(row) for row in candidates[:MAX_SESSION_ROWS]],
    }, any(len(rows) == limit for rows in (sources, changes, candidates))


def _note_history(cur, learner_id, source_id, catalog):
    """A source outside every session, with its correction chain."""
    cur.execute("""WITH RECURSIVE chain AS (
            SELECT id, learner_id FROM teachcopilot.memory_sources WHERE id=%s AND learner_id=%s
            UNION
            SELECT c.id, c.learner_id FROM chain r JOIN teachcopilot.memory_sources c
                ON c.corrects_source_id=r.id AND c.learner_id=r.learner_id
        )
        SELECT s.id AS source_id, s.author_role, s.content AS text, s.created_at, s.topic_id,
            s.approved, s.corrects_source_id
        FROM chain JOIN teachcopilot.memory_sources s ON s.id=chain.id
        ORDER BY s.source_order LIMIT %s""", (source_id, learner_id, MAX_SESSION_ROWS + 1))
    rows = cur.fetchall()
    note = _transcript(rows[:MAX_SESSION_ROWS])[0]
    root = rows[0]
    return {**note, "topic_id": root["topic_id"], "approved": root["approved"],
            "topic_title": _topic_title(catalog, root["topic_id"])}, len(rows) > MAX_SESSION_ROWS


def _lesson_history(cur, service, learner_id, lesson_id, catalog):
    """An approved plan that no session has used."""
    cur.execute("SELECT * FROM teachcopilot.unified_lessons WHERE learner_id=%s AND id=%s",
                (learner_id, lesson_id))
    row = cur.fetchone()
    return {**service._lesson_public(row, audience="teacher"), "task_catalog": row["task_catalog"],
            "topic_title": _topic_title(catalog, row["topic_id"])}, False


UNATTACHED_LESSON = """NOT EXISTS (SELECT 1 FROM teachcopilot.unified_lesson_states state
    WHERE state.learner_id=lesson.learner_id AND state.lesson_id=lesson.id)"""


def _timeline(cur, learner_id):
    """Every exportable record of the learner as ``(kind, id, created_at)`` in time order."""
    cur.execute("""SELECT 'session' AS kind, id::text AS id, created_at
            FROM teachcopilot.learning_sessions WHERE learner_id=%s
        UNION ALL
        SELECT 'note', id::text, created_at FROM teachcopilot.memory_sources
            WHERE learner_id=%s AND learning_session_id IS NULL AND corrects_source_id IS NULL
        UNION ALL
        SELECT 'lesson', lesson.id::text, lesson.created_at FROM teachcopilot.unified_lessons lesson
            WHERE lesson.learner_id=%s AND lesson.status='approved' AND """ + UNATTACHED_LESSON + """
        ORDER BY created_at, kind, id""", (learner_id, learner_id, learner_id))
    return cur.fetchall()


def _unexportable(cur, learner_id, include_derived):
    cur.execute("""SELECT
        EXISTS (SELECT 1 FROM teachcopilot.unified_lessons lesson
            WHERE lesson.learner_id=%s AND lesson.status<>'approved' AND """ + UNATTACHED_LESSON + """) AS drafts,
        EXISTS (SELECT 1 FROM teachcopilot.unified_personal_changes
            WHERE learner_id=%s AND session_id IS NULL)
        OR EXISTS (SELECT 1 FROM teachcopilot.unified_academic_candidates
            WHERE learner_id=%s AND session_id IS NULL) AS unlinked""",
        (learner_id, learner_id, learner_id))
    row = cur.fetchone()
    reasons = {"unapproved_lessons_omitted"} if row["drafts"] else set()
    if include_derived and row["unlinked"]:
        reasons.add("records_without_session_omitted")
    return reasons


def _in_dates(cur, learner_id, timeline, date_from, date_to):
    """Inclusive calendar days in the learner's learning timezone."""
    cur.execute("SELECT learning_timezone FROM teachcopilot.learners WHERE learner_id=%s", (learner_id,))
    row = cur.fetchone()
    zone = ZoneInfo(validate_timezone(row["learning_timezone"]) if row else DEFAULT_LEARNING_TIMEZONE)
    kept = []
    for item in timeline:
        day = item["created_at"].astimezone(zone).date()
        if (date_from is None or day >= date_from) and (date_to is None or day <= date_to):
            kept.append(item)
    return kept


def _quote(text):
    return "\n".join("> " + escape(line, quote=False) for line in (text or "").splitlines())


def _md_header(learner_id, fast):
    heading = f"# История ученика {escape(learner_id, quote=False)}\n\n## Быстрая память\n\n"
    if fast is None:
        return heading
    personal = fast["personal"]
    learning = fast["learning"]
    lines = []
    for key, label in (("interests", "Интересы"), ("avoided_interests", "Избегаемые темы")):
        values = ", ".join(item["value"] for item in personal[key])
        if values:
            lines.append(f"- {label} – {values}")
    lines.extend(f"- Предпочтение – {item['name']} = {item['value']}" for item in personal["preferences"])
    lines.extend(f"- Цель – {item['goal']}" for item in learning["goals"])
    lines.extend(f"- Наблюдение по теме {item['topic_id']} – "
                 f"{item.get('status') or 'подтверждено учителем'}. {item.get('notes') or ''}"
                 for item in learning["confirmed_observations"])
    # Accepted candidates that the card does not hold carry neither a count nor a status.
    lines.extend(f"- Ошибка – {item['error_tag']}, случаев {item['count']}" if item.get("count") is not None
                 else f"- Ошибка – {item['error_tag']} (подтверждена учителем)" for item in learning["errors"])
    lines.extend(f"- Приёмы помощи по теме {item['topic_id']} – {_json_text(item['strategies'])}"
                 for item in learning["help"])
    if unfinished := learning["unfinished"]:
        lines.append(f"- Незавершённое занятие – этап {unfinished['stage']}, "
                     f"задание {unfinished['pending_task_id'] or 'не задано'}")
    return heading + (escape("\n".join(lines), quote=False) if lines else "Нет записей.") + "\n\n"


def _md_message(message):
    blocks = [f"**{AUTHOR[message['author_role']]} · {message['created_at']}**\n" + _quote(message["text"])]
    blocks.extend(f"**Исправление учителя · {correction['created_at']}**\n" + _quote(correction["text"])
                  for correction in message["corrections"])
    return blocks


def _md_plan(lesson):
    blocks = [f"### План занятия · версия {lesson['revision']}", _quote(lesson["lesson_text"])]
    if lesson["answers_text"]:
        blocks.extend(("#### Ответы для учителя", _quote(lesson["answers_text"])))
    return blocks


def _md_note(note):
    topic = escape(note["topic_title"], quote=False)
    blocks = [f"## {note['created_at']} – Запись вне занятия – {topic}\n\nИсточник `{note['source_id']}`"]
    return "\n\n".join(blocks + _md_message(note)) + "\n\n"


def _md_lesson(lesson):
    topic = escape(lesson["topic_title"], quote=False)
    blocks = [f"## {lesson['created_at']} – План без занятия – {topic}\n\n"
              f"Урок `{lesson['lesson_id']}` · {lesson['status']}"]
    return "\n\n".join(blocks + _md_plan(lesson)) + "\n\n"


def _md_session(session):
    topic = escape(session["topic_title"], quote=False)
    blocks = [f"## {_iso(session['created_at'])} – {topic}\n\n"
              f"Сессия `{session['session_id']}` · {session['status']}"]
    if session["completed_at"]:
        blocks[0] += f" · завершена {_iso(session['completed_at'])}"
    if session["transcript"]:
        blocks.append("### Стенограмма")
        for message in session["transcript"]:
            blocks.extend(_md_message(message))
    if lesson := session["lesson"]:
        blocks.extend(_md_plan(lesson))
    if summary := session["summary"]:
        blocks.extend(("### Сводка занятия", _quote(summary["text"])))
    if session["personal_changes"]:
        blocks.append("### Личные изменения")
        for change in session["personal_changes"]:
            blocks.append(f"- {change['category']} · {change['operation']} · **{change['status']}**\n"
                          + _quote(change["value"]))
    if session["academic_candidates"]:
        blocks.append("### Учебные гипотезы")
        for candidate in session["academic_candidates"]:
            blocks.append(f"- {candidate['category']} · **{candidate['status']}**\n"
                          + _quote(_json_text(candidate["proposed_value"])))
    return "\n\n".join(blocks) + "\n\n"


def _fit_session(session, render, available):
    """Keep the largest fitting prefix of whole utterances with their corrections."""
    whole = render(session)
    if _bytes(whole) <= available:
        return whole, False
    prefix = render({**session, "transcript": []})
    if _bytes(prefix) > available:
        return "", True
    low, high = 0, len(session["transcript"])
    while high - low > 1:
        middle = (low + high) // 2
        part = render({**session, "transcript": session["transcript"][:middle]})
        if _bytes(part) <= available:
            low, prefix = middle, part
        else:
            high = middle
    return prefix, True


def export_history(service, learner_id, account, *, format, date_from=None, date_to=None,
                   offset=0, limit=None, include_derived=True):
    """One chronological slice of a learner's archive.

    ``offset`` and ``limit`` count sessions. Records outside sessions travel with
    the session before them, or with the first slice. ``include_derived`` is off
    when the personal memory switch is off.
    """
    if account["role"] not in TEACHER_ROLES:
        raise PermissionError("teacher or admin role required")
    if format not in ("json", "md"):
        raise ValueError("format must be json or md")
    if date_from is not None and date_to is not None and date_from > date_to:
        raise ValueError("from must not be after to")
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("offset must be nonnegative and limit positive")
    page = min(limit or MAX_SESSIONS, MAX_SESSIONS)
    markdown = format == "md"
    arrays = {"session": "sessions", "note": "standalone_notes", "lesson": "lesson_plans"}
    renderers = ({"session": _md_session, "note": _md_note, "lesson": _md_lesson} if markdown
                 else dict.fromkeys(arrays, _json_text))
    separator = "" if markdown else ","

    def header(fast):
        if markdown:
            off = "" if include_derived else "Память выключена.\n\n"
            return _md_header(learner_id, fast) + off
        return '{"learner_id":' + _json_text(learner_id) + ',"fast_memory":' + _json_text(fast)

    def footer(reasons, next_offset):
        if markdown:
            if not reasons:
                return ""
            text = f"**{TRUNCATION_NOTE}**\n\nПричины: " + "; ".join(
                TRUNCATION_REASONS[code] for code in reasons) + ".\n"
            return text + ("" if next_offset is None else f"\nПродолжение выгрузки: offset={next_offset}.\n")
        fields = {"truncated": bool(reasons), "truncation_note": TRUNCATION_NOTE if reasons else None,
                  "truncation_reasons": reasons, "next_offset": next_offset}
        return "," + _json_text(fields)[1:]

    def assemble(start, chunks, reasons, next_offset):
        if markdown:
            body = "".join(chunk for _, chunk in chunks)
        else:
            body = "".join(',"' + name + '":[' + separator.join(
                chunk for kind, chunk in chunks if arrays[kind] == name) + "]" for name in arrays.values())
        return start + body + footer(reasons, next_offset)

    store = service.store
    chunks, skipped, next_offset = [], set(), None
    with store._connect() as conn, conn.cursor() as cur:
        conn.set_session(readonly=True, isolation_level="REPEATABLE READ")
        admin = account["role"] == "admin"
        if learner_fully_erased(cur, learner_id, account["id"], admin=admin):
            raise LookupError("ученик не найден")
        if not admin:
            cur.execute("""SELECT 1 FROM teachcopilot.account_learners
                WHERE account_id=%s AND learner_id=%s AND relationship='teacher'""",
                (account["id"], learner_id))
            if cur.fetchone() is None:
                raise PermissionError("learner access denied")
        if not include_derived:
            skipped.add("personal_memory_disabled")
        start = header(service._fast_memory(learner_id) if include_derived else None)
        # Reserve the longest possible ending before any record is placed.
        overhead = _bytes(assemble("", [], list(TRUNCATION_REASONS), 10 ** 9))
        if _bytes(start) > MAX_EXPORT_BYTES - overhead:
            start = header(None)
            skipped.add("fast_memory_size_limit")
        room = MAX_EXPORT_BYTES - overhead - _bytes(start)
        catalog = store.catalog()
        skipped |= _unexportable(cur, learner_id, include_derived)
        timeline = _timeline(cur, learner_id)
        if date_from is not None or date_to is not None:
            kept = _in_dates(cur, learner_id, timeline, date_from, date_to)
            if len(kept) < len(timeline):
                skipped.add("date_filter")
            timeline = kept
        positions = [index for index, item in enumerate(timeline) if item["kind"] == "session"]
        first = 0 if offset == 0 else positions[offset] if offset < len(positions) else len(timeline)
        last = positions[offset + page] if offset + page < len(positions) else len(timeline)
        if first:
            skipped.add("offset")
        if last < len(timeline):
            skipped.add("session_limit")
            next_offset = offset + page
        ordinal = offset - 1
        for item in timeline[first:last]:
            kind = item["kind"]
            if kind == "session":
                ordinal += 1
                record, row_limit_hit = _session_history(cur, service, learner_id, item["id"],
                                                         catalog, include_derived)
                chunk, cut = _fit_session(record, renderers[kind], room)
            else:
                if kind == "note":
                    record, row_limit_hit = _note_history(cur, learner_id, item["id"], catalog)
                else:
                    record, row_limit_hit = _lesson_history(cur, service, learner_id, item["id"], catalog)
                chunk = renderers[kind](record)
                cut = _bytes(chunk) > room
                chunk = "" if cut else chunk
            if row_limit_hit:
                skipped.add("note_row_limit" if kind == "note" else "session_row_limit")
            if chunk:
                chunks.append((kind, chunk))
                room -= _bytes(chunk) + _bytes(separator)
            if cut:
                skipped.add("size_limit")
                # Resume at the session group that did not fit, always moving forward.
                resume = max(ordinal, offset + 1)
                next_offset = resume if resume < len(positions) else None
                break
    reasons = [code for code in TRUNCATION_REASONS if code in skipped]
    return assemble(start, chunks, reasons, next_offset)
