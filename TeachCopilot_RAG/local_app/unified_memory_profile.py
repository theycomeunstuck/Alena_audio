"""Effective personal profile: manual values plus the durable change replay.

The effective projection starts from the manual/profile (learner card) values
and replays applied durable change events in source order. Keys are compared
consistently (whitespace-collapsed, case-folded), a removal suppresses the
matching original card value as well as conversation-added values, and an
avoidance never removes an interest: interest and avoided story theme are
separate categories. Reverted events and their revert markers are skipped, so
a rollback restores the previous effective value without touching history.

An ``update`` replaces the most recent value that has the same key. For a
preference the key is its topic (``preference_topic``): answer order, pace,
visuals or explanation detail. Interests and avoided themes have no topics, so
their key is the value itself and an update never drops another one. A
preference of an unrecognized topic replaces nothing. The two halves of a
replacement (shared ``replacement_id``) follow the same rule when the removal
does not name a saved wording.

Pure functions only: no store, no model, no I/O. The facade feeds this module
from the learner card and the store's ordered durable change events.
"""
from __future__ import annotations

import re
from datetime import date, datetime


# Topics of a stated preference, checked in this order: word stems, then whole words.
_PREFERENCE_TOPICS = (
    ("answer_order", ("ответ", "самостоятел"), ("сам", "сама", "самому", "самой")),
    ("pace", ("медлен", "быстр", "темп", "тороп", "спеш"), ()),
    ("visuals", ("картин", "рисун", "рисов", "схем", "наглядн", "видео", "диаграм", "чертеж"), ()),
    ("explanation_detail", ("подробн", "кратк", "коротк", "длинн", "объясн", "подсказ", "шаг",
                            "пошагов"), ()),
)
# Learner-card slots, for stored values that are codes rather than Russian words.
_CARD_PREFERENCE_TOPICS = {"explanation_style": "explanation_detail", "pace": "pace",
                           "prefers_visual": "visuals"}


def normalize_fact_key(value):
    """Consistent comparison key for personal fact values."""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).casefold()


def preference_topic(value, name=None):
    """Topic shared by preferences that replace each other, or None if unknown."""
    words = re.findall(r"[^\W_]+", normalize_fact_key(value).replace("ё", "е"))
    for topic, stems, exact in _PREFERENCE_TOPICS:
        if any(word.startswith(stems) or word in exact for word in words):
            return topic
    return _CARD_PREFERENCE_TOPICS.get(name)


def _replacement_id(event):
    return next((ref["replacement_id"] for ref in event.get("source_refs") or []
                 if isinstance(ref, dict) and ref.get("replacement_id")), None)


def _without_latest_on_topic(items, topic, keep_key=None):
    """Drop the most recent item of one preference topic; report whether one was."""
    if topic is not None:
        for index in range(len(items) - 1, -1, -1):
            item = items[index]
            if (normalize_fact_key(item.get("value")) != keep_key
                    and preference_topic(item.get("value"), item.get("name")) == topic):
                return items[:index] + items[index + 1:], True
    return items, False


def _iso(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _without_quotes(refs):
    """Review quotes stay on the stored record; projections that reach prompts keep ids."""
    return [{key: value for key, value in ref.items() if key != "text"} if isinstance(ref, dict) else ref
            for ref in refs or []]


def _item(value, origin, *, source_refs=None, evidence=None, event=None, confirmations=None):
    item = {"value": value, "origin": origin,
            "source_refs": list(source_refs or [])}
    if evidence:
        item["evidence"] = [dict(entry) for entry in evidence]
    if event is not None:
        # Literal evidence, actual source ids, status, event/date and scope of
        # the applied change that produced this effective value.
        item["change_id"] = str(event["id"])
        item["event_at"] = _iso(event.get("created_at"))
        item["scope"] = event.get("scope")
        item["status"] = event.get("status")
        item["explicit_durable"] = bool(event.get("explicit_durable"))
    if confirmations:
        item["confirmations"] = list(confirmations)
    return item


def replay_personal_changes(profile, events):
    """Replay ordered durable change events over the manual profile items.

    ``profile`` maps category to the manual items:
    ``{"interests": [...], "avoided_interests": [...], "preferences": [...]}``.
    Interest/avoided items are ``{"value", "source_refs"}``; preference items
    are ``{"name", "value", "source_refs"}``.

    ``events`` are durable personal change events in source order (the store
    guarantees the order). Each event is a dict with ``id``, ``category``,
    ``operation``, ``value``, ``scope``, ``status``, ``explicit_durable``,
    ``source_refs``, ``evidence``, ``reverts_id`` and ``created_at``.

    Returns the same three buckets with effective items only.
    """
    buckets = {"interest": [], "avoided_interest": [], "preference": []}
    profile_map = {
        "interest": profile.get("interests") or [],
        "avoided_interest": profile.get("avoided_interests") or [],
        "preference": profile.get("preferences") or [],
    }
    effective = {
        "interest": [_item(str(item["value"]), "profile", source_refs=item.get("source_refs"))
                     for item in profile_map["interest"] if str(item.get("value") or "").strip()],
        "avoided_interest": [_item(str(item["value"]), "profile", source_refs=item.get("source_refs"))
                             for item in profile_map["avoided_interest"] if str(item.get("value") or "").strip()],
        "preference": [_item(str(item["value"]), "profile",
                             source_refs=item.get("source_refs"),
                             ) for item in profile_map["preference"] if str(item.get("value") or "").strip()],
    }
    for index, item in enumerate(effective["preference"]):
        name = str(profile_map["preference"][index].get("name") or "")
        if name:
            item["name"] = name

    reverted = {event["reverts_id"] for event in events if event.get("reverts_id")}
    unmatched_removals = set()
    for event in events:
        if event.get("reverts_id") or event["id"] in reverted:
            continue
        if event.get("status") != "applied" or event.get("scope") != "durable":
            # Session-scoped and undecided events never reach the effective
            # projection; the store normally filters them already.
            continue
        category = event.get("category")
        if category not in buckets:
            continue
        items = effective[category]
        key = normalize_fact_key(event.get("value"))
        if not key:
            continue
        operation = event.get("operation")
        replacement = _replacement_id(event)
        pair = (event.get("run_id"), replacement)
        if operation == "remove":
            effective[category] = [item for item in items
                                   if normalize_fact_key(item.get("value")) != key]
            if replacement and len(effective[category]) == len(items):
                # The removal paraphrased the saved wording: use its topic, or
                # leave the decision to the topic of the new value.
                dropped = False
                if category == "preference":
                    effective[category], dropped = _without_latest_on_topic(
                        items, preference_topic(event.get("value")))
                if not dropped:
                    unmatched_removals.add(pair)
            continue
        if operation not in ("add", "update"):
            continue
        replaces = pair in unmatched_removals if replacement else operation == "update"
        if replaces and category == "preference":
            unmatched_removals.discard(pair)
            effective[category], _ = _without_latest_on_topic(
                items, preference_topic(event.get("value")), keep_key=key)
        existing = next((item for item in effective[category]
                         if normalize_fact_key(item.get("value")) == key), None)
        if existing is not None:
            # The same fact stated again confirms the existing value; the
            # manual value stays authoritative for its provenance.
            confirmations = list(existing.get("confirmations") or [])
            confirmations.append({"change_id": str(event["id"]),
                                  "event_at": _iso(event.get("created_at")),
                                  "source_refs": _without_quotes(event.get("source_refs"))})
            existing["confirmations"] = confirmations
            continue
        refs = _without_quotes(event.get("source_refs"))
        if not refs:
            refs = [{"kind": "unified_personal_change", "change_id": str(event["id"])}]
        item = _item(str(event.get("value")).strip(), "conversation",
                     source_refs=refs, evidence=event.get("evidence"), event=event)
        if category == "preference":
            item["name"] = "stated_preference"
        effective[category].append(item)
    return {"interests": effective["interest"],
            "avoided_interests": effective["avoided_interest"],
            "preferences": effective["preference"]}


def merge_accepted_academic_facts(learning, candidates):
    """Include recent teacher-reviewed facts alongside the card projection."""
    fields = {
        "error_pattern": ("errors", "error_tag", "error_tag"),
        "knowledge_observation": ("confirmed_observations", "notes", "note"),
        "learning_goal": ("goals", "goal", "goal"),
    }
    seen = {section: {(item.get("topic_id"), normalize_fact_key(item.get(field))) for item in learning[section]}
            for section, field, _ in fields.values()}
    accepted = {section: [] for section in seen}
    for candidate in candidates:
        section, field, source_field = fields[candidate["category"]]
        value = candidate["proposed_value"]
        topic_id = value.get("topic_id")
        text = value.get(source_field) or value.get("note")
        key = (topic_id, normalize_fact_key(text))
        if not topic_id or not key[1] or key in seen[section]:
            continue
        seen[section].add(key)
        refs = candidate.get("source_refs") or []
        if candidate["category"] != "error_pattern":
            # An accepted error keeps its two quotes in fast memory, as before.
            refs = _without_quotes(refs)
        accepted[section].append({
            "topic_id": topic_id,
            field: text,
            "origin": "teacher_accepted_candidate",
            "source_refs": [
                {"kind": "academic_candidate", "candidate_id": str(candidate["id"])},
                *refs,
            ],
        })
    for section, facts in accepted.items():
        learning[section][:0] = facts
