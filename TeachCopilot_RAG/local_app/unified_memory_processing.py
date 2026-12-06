"""Session processing: source-linked summaries and validated memory extraction.

The model is used through the injected ``model_call(messages, purpose, schema)``
hook (or the runtime's local admission path). Every proposal is validated by
code against the session snapshot: schema, provenance and literal evidence.
The model never writes numbers and never applies academic state directly.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from .unified_memory_profile import normalize_fact_key


SUMMARY_CHUNK_PROMPT = "session_summary_chunk_v1"
SUMMARY_REDUCE_PROMPT = "session_summary_reduce_v1"
EXTRACT_PROMPT = "personal_extract_v1"
PROMPT_DIR_RECIPE = "unified_memory_v2"

SUMMARY_HEADING_STUDIED = "Что изучали"
SUMMARY_HEADING_ACHIEVED = "Что получилось"
SUMMARY_HEADING_REPEAT = "Что стоит повторить"
SUMMARY_HEADING_NEXT = "Следующий шаг"

SUMMARY_CHUNK_SCHEMA = {
    "type": "object",
    "properties": {
        "studied": {"type": "array", "items": {"type": "string"}},
        "achieved": {"type": "array", "items": {"type": "string"}},
        "repeat": {"type": "array", "items": {"type": "string"}},
        "next_step": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["studied", "achieved", "repeat", "next_step"],
    "additionalProperties": False,
}

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": ["interest", "avoided_interest", "preference"]},
                    "operation": {"type": "string", "enum": ["add", "update", "remove"]},
                    "value": {"type": "string"},
                    "scope": {"type": "string", "enum": ["durable", "session"]},
                    "explicit_durable": {"type": "boolean"},
                    "source_id": {"type": "string"},
                    "evidence_text": {"type": "string"},
                },
                "required": ["category", "operation", "value", "scope", "explicit_durable",
                             "source_id", "evidence_text"],
                "additionalProperties": False,
            },
        },
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string",
                                 "enum": ["knowledge_observation", "error_pattern", "learning_goal"]},
                    "proposed_value": {"type": "object"},
                    "source_id": {"type": "string"},
                    "evidence_text": {"type": "string"},
                    "supporting_evidence": {
                        "type": ["object", "null"],
                        "properties": {"source_id": {"type": "string"},
                                       "evidence_text": {"type": "string"}},
                        "required": ["source_id", "evidence_text"],
                        "additionalProperties": False,
                    },
                },
                "required": ["category", "proposed_value", "source_id", "evidence_text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["changes", "candidates"],
    "additionalProperties": False,
}

MAX_LIST_ITEMS = 30
MAX_ITEM_CHARS = 400
EXTRACTION_CONTEXT_ITEMS = 16
EXTRACTION_QUOTE_CHARS = 300


def compact_durable_facts(fast_memory, topic_id):
    personal = fast_memory["personal"]
    facts = {section: [
        {key: item[key][:200] for key in ("name", "value") if isinstance(item.get(key), str)}
        for item in items[-8:]
    ] for section, items in personal.items()}
    learning = fast_memory["learning"]
    for section, keys in (
        ("goals", ("topic_id", "goal")),
        ("confirmed_observations", ("topic_id", "status", "notes")),
        ("errors", ("topic_id", "error_tag")),
    ):
        relevant = [item for item in learning[section] if item.get("topic_id") == topic_id]
        facts[section] = [{key: item[key][:200] for key in keys if isinstance(item.get(key), str)}
                          for item in relevant[:4]]
    return facts


def _warning(code, **detail):
    return {"code": code, **detail}


def source_fingerprint(sources):
    """Order-bound fingerprint of the exact session snapshot."""
    canonical = [{"source_id": source["source_id"], "author_role": source["author_role"],
                  "text": source["text"], "delivery_status": source.get("delivery_status")}
                 for source in sources]
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def prompt_recipe(hashes):
    """Recipe identity binds the exact prompt files in one stable string."""
    joined = "|".join(f"{name}:{hashes[name]}" for name in sorted(hashes))
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    return f"{PROMPT_DIR_RECIPE}:{digest}"


def session_model_messages(sources):
    """Map snapshot sources onto role-tagged messages for chunking."""
    messages = []
    for source in sources:
        role = "assistant" if source["author_role"] == "assistant" else "user"
        text = source["text"]
        if not isinstance(text, str) or not text.strip():
            continue
        messages.append({"source_id": source["source_id"], "role": role, "text": text,
                         "learning_session_id": source.get("session_id") or source.get("learning_session_id")})
    return messages


def summarize_text(result):
    """Render the four lesson-agent headings from a reduce result."""
    lists = []
    for heading, key in ((SUMMARY_HEADING_STUDIED, "studied"), (SUMMARY_HEADING_ACHIEVED, "achieved"),
                         (SUMMARY_HEADING_REPEAT, "repeat"), (SUMMARY_HEADING_NEXT, "next_step")):
        items = [str(item).strip() for item in (result.get(key) or []) if str(item).strip()][:MAX_LIST_ITEMS]
        lines = [f"- {item}" for item in items] or ["- (нет данных)"]
        lists.append("\n".join([heading, *lines]))
    return "\n\n".join(lists)


def _bounded_list(values):
    if not isinstance(values, list):
        return []
    items = []
    for value in values[:MAX_LIST_ITEMS]:
        text = str(value).strip()
        if text:
            items.append(text[:MAX_ITEM_CHARS])
    return items


def normalize_chunk_summary(payload):
    if not isinstance(payload, dict):
        raise ValueError("summary chunk must be an object")
    return {key: _bounded_list(payload.get(key)) for key in ("studied", "achieved", "repeat", "next_step")}


def reduce_chunk_summaries(summaries):
    """Deterministic merge of chunk summaries without another model round trip.

    The reduce model call is still made for quality; this merge is the
    deterministic fallback used when the reduce call itself fails, and the
    de-duplication basis applied to the model result.
    """
    merged = {key: [] for key in ("studied", "achieved", "repeat", "next_step")}
    for summary in summaries:
        for key in merged:
            for item in summary.get(key) or []:
                if item not in merged[key]:
                    merged[key].append(item)
    return {key: values[:MAX_LIST_ITEMS] for key, values in merged.items()}


_MIN_EVIDENCE_WORDS = 3
_MIN_EVIDENCE_CHARS = 12
_WORD_RE = re.compile(r"[^\W_]+")
# A line break alone does not end a sentence: it must not hide a "не".
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])\s+|\n\s*\n")
_CLAUSE_BREAK_RE = re.compile(rf";|{_SENTENCE_BREAK_RE.pattern}")
# Markers are whole normalized words of the source sentence that holds the value.
_NEGATION_RE = re.compile(r"не|нет|ни|надоел[аио]?|ненави[дж]\w*|неинтерес\w*|разлюб\w*"
                          r"|перестал[аио]?|перестань(?:те)?|перестаю|перестану")
_TEMPORARY_RE = re.compile(r"сегодня|сегодняшн\w*|сейчас|щас|пока")
_PAST_RE = re.compile(r"раньше")
# Only an inflectional ending may differ between a value word and a quoted word.
_NOMINAL_ENDINGS = tuple("""иями ями ами ией иях иям ием ого его ому ему ыми ими ия ие ии ию ий ый
    ой ая яя ое ее ые ую юю ей ов ев ам ям ах ях ом ем им ым ых их а я о е у ю ы и ь й""".split())
_VERB_ENDINGS = tuple("ться тся йте ешь ишь ете ите ть ет ит ют ут ят ат ла ло ли л".split())
_MIN_QUOTE_CHARS = 6
_FORMULA_RE = re.compile(r"[=+*/^<>×÷−\[\]{}]|[A-Za-z_]\w*\(|[A-Za-z]\w*[_.][A-Za-z_]\w*")
_FILLER_WORDS = frozenset("""а ага без бы в вам вас вот все всего где да даже для до его ее если еще
    же за и из или им их к как когда ладно ли мне меня мой мы на над не нет ни но ну о об ой ок окей
    он она они оно от по под понял поняла понятно при про с сейчас сегодня так там тебе тебя теперь
    то тоже только тут ты у угу уже хорошо что чтобы эта эти это этот я""".split())


def _find_literal_evidence(evidence_text, source_text):
    """Require the quoted evidence to be a literal substring of the source."""
    if not isinstance(evidence_text, str) or not evidence_text.strip():
        return False
    needle = " ".join(evidence_text.split()).casefold()
    haystack = " ".join(source_text.split()).casefold()
    return bool(needle) and needle in haystack


def _normalized_words(text):
    """Casefold, normalize ё->е, strip punctuation, and split into words."""
    if not isinstance(text, str):
        return []
    normalized = unicodedata.normalize("NFC", text).casefold().replace("ё", "е")
    return _WORD_RE.findall(normalized)


def _is_meaningful_evidence(evidence_text):
    """Require at least 3 words or 12 non-space characters after normalization."""
    words = _normalized_words(evidence_text)
    if len(words) >= _MIN_EVIDENCE_WORDS:
        return True
    return sum(len(word) for word in words) >= _MIN_EVIDENCE_CHARS


def _word_forms(word):
    """The word itself plus its stems after removing one inflectional ending."""
    bases = [word, word[:-2]] if len(word) > 5 and word.endswith(("ся", "сь")) else [word]
    forms = set(bases)
    for base in bases:
        for endings, minimum in ((_NOMINAL_ENDINGS, 3), (_VERB_ENDINGS, 4)):
            forms.update(base[:-len(ending)] for ending in endings
                         if base.endswith(ending) and len(base) - len(ending) >= minimum)
    return forms


def _word_in(word, words):
    """Whole-word match up to inflection; a shared prefix is not enough."""
    forms = _word_forms(word)
    return any(forms & _word_forms(other) for other in words)


def _key_words(value):
    words = _normalized_words(value)
    if len(words) <= 2:
        return words
    return ([word for word in words if len(word) >= 4]
            or [word for word in words if len(word) >= 3] or words)


def _value_supported_by_evidence(value, evidence_text):
    """Check that every key word of the value is one of the quoted words."""
    key_words = _key_words(value)
    evidence_words = _normalized_words(evidence_text)
    return bool(key_words) and all(_word_in(word, evidence_words) for word in key_words)


def _normalized_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def _literal_value_clause(value, source_text):
    """Find the shortest source clause containing the whole normalized value."""
    needle = _normalized_text(value).replace("ё", "е")
    if not _WORD_RE.search(needle):
        return None
    pattern = re.compile(r"(?<!\w)" + re.escape(needle) + r"(?!\w)")
    clauses = (part.strip() for part in _CLAUSE_BREAK_RE.split(source_text))
    return min((clause for clause in clauses
                if pattern.search(_normalized_text(clause).replace("ё", "е"))),
               key=len, default=None)


def _quoted_sentences(evidence_text, source_text):
    """``(quoted_words, sentence_words)`` for each source sentence a quote covers.

    The result is empty when the quote only matches by cutting into a word.
    """
    sentences = [part for part in map(_normalized_text, _SENTENCE_BREAK_RE.split(source_text)) if part]
    haystack = " ".join(sentences)
    needle = _normalized_text(evidence_text)
    pattern = re.escape(needle)
    if re.match(r"\w", needle):
        pattern = r"(?<!\w)" + pattern
    if re.search(r"\w$", needle):
        pattern += r"(?!\w)"
    covered = []
    for match in re.finditer(pattern, haystack):
        offset = 0
        for sentence in sentences:
            start = max(match.start() - offset, 0)
            end = min(match.end() - offset, len(sentence))
            if start < end:
                covered.append((_normalized_words(sentence[start:end]), _normalized_words(sentence)))
            offset += len(sentence) + 1
    return covered


def _is_hedged(category, operation, value, covered):
    """True when a negation or temporary marker stands next to the quoted value.

    "Next to" means the same source sentence, so a quote cannot cut the marker
    away. A withdrawal and an avoided theme are expected to be negative: for a
    removal only temporary wording counts, for an avoidance temporary or past.
    """
    if operation == "remove":
        markers = (_TEMPORARY_RE,)
    elif category == "avoided_interest":
        markers = (_TEMPORARY_RE, _PAST_RE)
    else:
        markers = (_NEGATION_RE, _TEMPORARY_RE, _PAST_RE)

    def marked(words):
        return any(marker.fullmatch(word) for marker in markers for word in words)

    key_words = _key_words(value)
    hits = [sum(_word_in(word, quoted) for word in key_words) for quoted, _ in covered]
    best = max(hits, default=0)
    # The sentences carrying most of the value must be clean, and no key word
    # may be available only from a marked sentence.
    if any(marked(sentence) for (_, sentence), count in zip(covered, hits) if count == best):
        return True
    return any(
        any(_word_in(word, quoted) for quoted, _ in covered)
        and not any(_word_in(word, quoted) for quoted, sentence in covered if not marked(sentence))
        for word in key_words)


def _auto_apply_blocker(category, operation, value, evidence_text, source, *, saved_removal):
    """Warning code that keeps an explicit durable claim a proposal, or None."""
    if source.get("superseded_by"):
        return "superseded_source"
    if not _is_meaningful_evidence(evidence_text):
        return "weak_evidence"
    covered = _quoted_sentences(evidence_text, source["text"])
    if not covered:
        return "evidence_not_whole_words"
    # A replacement withdraws the saved wording, which the new statement need
    # not repeat.
    if not saved_removal and not _value_supported_by_evidence(value, evidence_text):
        return "value_not_in_evidence"
    if _is_hedged(category, operation, value, covered):
        return "negated_or_temporary_evidence"
    return None


def _is_error_quote(quote):
    """A quote that can show a mistake, unlike a bare yes, no or filler phrase."""
    if len(" ".join(quote.split())) < _MIN_QUOTE_CHARS:
        return False
    if any(char.isdigit() for char in quote) or _FORMULA_RE.search(quote):
        return True
    return sum(len(word) > 1 and word not in _FILLER_WORDS for word in _normalized_words(quote)) >= 2


def _quote_identity(quote):
    """Words and operators of a quote, ignoring case, spacing and punctuation."""
    normalized = unicodedata.normalize("NFC", quote).casefold().replace("ё", "е")
    return re.findall(r"\w+|[^\w\s.,!?…;\"'«»]", normalized)


def _is_replacement(operations):
    return "remove" in operations and bool({"add", "update"} & set(operations))


def link_replacements(changes):
    """Make each replacement one decision.

    A removal plus an addition or update of the same category from the same
    evidence source share a replacement id and one status: applied only when
    every part may be applied. Removals come first so that replay sees them
    first. Safe to call again on already linked changes.
    """
    groups = {}
    for change in changes:
        groups.setdefault((change["category"], change["source_id"]), []).append(change)
    linked, emitted = [], set()
    for change in changes:
        category, source_id = key = (change["category"], change["source_id"])
        members = groups[key]
        if not _is_replacement([member["operation"] for member in members]):
            linked.append(change)
            continue
        if key in emitted:
            continue
        emitted.add(key)
        digest = hashlib.sha256(f"{category}|{source_id}".encode("utf-8")).hexdigest()[:16]
        replacement_id = f"repl-{digest}"
        status = "applied" if all(member["status"] == "applied" for member in members) else "proposed"
        for member in sorted(members, key=lambda item: item["operation"] != "remove"):
            member.update(status=status, replacement_id=replacement_id)
            member["source_refs"] = [{**member["source_refs"][0], "replacement_id": replacement_id},
                                     *member["source_refs"][1:]]
            linked.append(member)
    return linked


def _numeric_fields(value):
    found = []
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        found.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            found.extend(_numeric_fields(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_numeric_fields(item))
    return found


def _source_belongs_to_session(source, sources_by_id, session_id):
    """Verify source belongs to the processed session or its correction chain."""
    if session_id is None:
        return True
    target = str(session_id)
    visited = set()
    current = source
    while isinstance(current, dict):
        if current.get("session_id") is not None:
            return str(current["session_id"]) == target
        parent_id = current.get("corrects_source_id")
        if not parent_id or parent_id in visited:
            return False
        visited.add(parent_id)
        current = sources_by_id.get(parent_id)
    return False


def _candidate_source_eligible(source, sources_by_id, session_id):
    """Candidates may cite student utterances or approved teacher sources of this session."""
    role = source.get("author_role")
    if role == "student":
        return _source_belongs_to_session(source, sources_by_id, session_id)
    if role == "teacher" and bool(source.get("approved")):
        return _source_belongs_to_session(source, sources_by_id, session_id)
    return False


def _catalog_topic_ids(catalog):
    if isinstance(catalog, dict):
        return {
            str(topic_id) for topic_id, entry in catalog.items()
            if isinstance(topic_id, str) and topic_id.strip()
            and not (isinstance(entry, dict) and entry.get("deprecated"))
        }
    if isinstance(catalog, (set, frozenset, list, tuple)):
        return {str(item) for item in catalog if isinstance(item, str) and item.strip()}
    return set()


def _resolve_candidate_topic(proposed_value, session_topic, catalog):
    """Validate candidate topic_id or rewrite unambiguously to session_topic."""
    raw_topic = proposed_value.get("topic_id")
    if raw_topic is not None and not isinstance(raw_topic, str):
        return None
    cand_topic = raw_topic.strip() if isinstance(raw_topic, str) else ""
    sess_topic = session_topic.strip() if isinstance(session_topic, str) else ""
    has_session_topic = bool(sess_topic and sess_topic != "general")
    known_topics = _catalog_topic_ids(catalog)

    if has_session_topic:
        if cand_topic == sess_topic:
            return sess_topic
        if not cand_topic or cand_topic == "general":
            return sess_topic
        if isinstance(catalog, dict) and isinstance(catalog.get(sess_topic), dict):
            synonyms = {
                str(alias).strip()
                for alias in (catalog[sess_topic].get("synonyms") or [])
                if isinstance(alias, str) and alias.strip()
            }
            if cand_topic in synonyms and (cand_topic not in known_topics or cand_topic == sess_topic):
                return sess_topic
        return None

    if cand_topic and cand_topic != "general" and cand_topic in known_topics:
        return cand_topic
    return None


def validate_extraction(payload, chunk, sources_by_id, *, session_id=None, session_topic=None,
                        catalog=None, earlier_student_sources=None, saved_facts=None,
                        auto_apply_facts=True):
    """Validate one extraction result; keep only code-verified items.

    The prompt chooses semantic candidates; this function validates schema,
    provenance and literal evidence, then decides applicability. Items that
    fail validation never reach storage; each failure becomes a warning.
    ``saved_facts`` maps a personal category to the values already remembered.
    """
    if not isinstance(payload, dict):
        raise ValueError("extraction result must be an object")
    changes, candidates, warnings = [], [], []
    chunk_source_ids = set(chunk.get("source_ids") or [])
    earlier_student_sources = earlier_student_sources or {}
    saved = {category: {normalize_fact_key(value) for value in values}
             for category, values in (saved_facts or {}).items()}
    raw_changes = payload.get("changes") or []
    proposed_operations = {}
    for raw in raw_changes:
        if isinstance(raw, dict):
            group = (str(raw.get("category")), str(raw.get("source_id")))
            proposed_operations.setdefault(group, []).append(str(raw.get("operation")))
    replacements = {group for group, operations in proposed_operations.items()
                    if _is_replacement(operations)}
    validated = {}
    seen_changes = set()
    for raw in raw_changes:
        if not isinstance(raw, dict):
            warnings.append(_warning("malformed_change"))
            continue
        category = raw.get("category")
        operation = raw.get("operation")
        value = raw.get("value")
        scope = raw.get("scope")
        explicit = raw.get("explicit_durable")
        source_id = raw.get("source_id")
        evidence_text = raw.get("evidence_text")
        source = sources_by_id.get(source_id) if isinstance(source_id, str) else None
        if category not in ("interest", "avoided_interest", "preference"):
            warnings.append(_warning("invalid_category", category=category))
            continue
        if operation not in ("add", "update", "remove"):
            warnings.append(_warning("invalid_operation", operation=operation))
            continue
        if source is None or source_id not in chunk_source_ids:
            warnings.append(_warning("unavailable_source", source_id=str(source_id)[:64]))
            continue
        if source["author_role"] != "student":
            warnings.append(_warning("personal_evidence_not_student", source_id=source_id))
            continue
        # A-report F2: a remove also names the fact being withdrawn, so the
        # value must be a nonempty literal for every operation.
        if not isinstance(value, str) or not value.strip() or len(value) > 200:
            warnings.append(_warning("invalid_value", source_id=source_id))
            continue
        if not _find_literal_evidence(evidence_text, source["text"]):
            if isinstance(evidence_text, str) and evidence_text.strip():
                evidence_text = _literal_value_clause(value, source["text"])
            else:
                evidence_text = None
            if evidence_text is None:
                warnings.append(_warning("evidence_not_literal", source_id=source_id))
                continue
        if scope not in ("durable", "session"):
            warnings.append(_warning("invalid_scope", scope=scope))
            continue
        if explicit is not True and scope == "durable":
            # Non-explicit durable claims stay proposals for teacher review.
            status = "proposed"
        elif scope == "session":
            # Temporary requests belong to session state, not durable facts.
            warnings.append(_warning("session_scope_not_durable", source_id=source_id))
            continue
        else:
            saved_removal = (operation == "remove" and (category, source_id) in replacements
                             and normalize_fact_key(value) in saved.get(category, ()))
            blocker = _auto_apply_blocker(category, operation, value, evidence_text, source,
                                          saved_removal=saved_removal)
            status = "applied" if auto_apply_facts and not blocker else "proposed"
            if blocker:
                warnings.append(_warning(blocker, source_id=source_id))
        group = (category, source_id)
        validated[group] = validated.get(group, 0) + 1
        # Both halves of a replacement stay with their own source.
        key = (category, operation, value, status, source_id if group in replacements else None)
        if key in seen_changes:
            continue
        seen_changes.add(key)
        changes.append({"category": category, "operation": operation,
                        "value": value,
                        "scope": scope, "status": status, "explicit_durable": explicit is True,
                        "source_id": source_id,
                        "evidence": [{"source_id": source_id, "text": str(evidence_text)[:300]}],
                        "source_refs": [{"kind": "conversation_source", "source_id": source_id,
                                         "author_role": source["author_role"],
                                         "session_id": source.get("session_id"),
                                         "text": evidence_text[:EXTRACTION_QUOTE_CHARS]}]})
    # A replacement that lost a part to validation is never applied half way:
    # the surviving parts wait for the teacher.
    for change in changes:
        group = (change["category"], change["source_id"])
        if (group in replacements and validated[group] < len(proposed_operations[group])
                and change["status"] == "applied"):
            change["status"] = "proposed"
            warnings.append(_warning("replacement_incomplete", source_id=change["source_id"]))
    changes = link_replacements(changes)
    seen_candidates = set()
    for raw in payload.get("candidates") or []:
        if not isinstance(raw, dict):
            warnings.append(_warning("malformed_candidate"))
            continue
        category = raw.get("category")
        proposed_value = raw.get("proposed_value")
        source_id = raw.get("source_id")
        evidence_text = raw.get("evidence_text")
        source = sources_by_id.get(source_id) if isinstance(source_id, str) else None
        if category not in ("knowledge_observation", "error_pattern", "learning_goal"):
            warnings.append(_warning("invalid_category", category=category))
            continue
        if source is None or source_id not in chunk_source_ids:
            warnings.append(_warning("unavailable_source", source_id=str(source_id)[:64]))
            continue
        if not _candidate_source_eligible(source, sources_by_id, session_id):
            warnings.append(_warning("candidate_evidence_not_learner", source_id=source_id))
            continue
        if not _find_literal_evidence(evidence_text, source["text"]):
            warnings.append(_warning("evidence_not_literal", source_id=source_id))
            continue
        if not isinstance(proposed_value, dict) or not proposed_value:
            warnings.append(_warning("invalid_proposed_value", source_id=source_id))
            continue
        numbers = _numeric_fields(proposed_value)
        if numbers:
            # The model must never author a mastery delta; discard and warn.
            warnings.append(_warning("numeric_proposal_discarded", source_id=source_id))
            continue
        resolved_topic = _resolve_candidate_topic(proposed_value, session_topic, catalog)
        if not resolved_topic:
            warnings.append(_warning("candidate_topic_invalid", source_id=source_id))
            continue
        normalized_value = {str(k): str(v)[:500] for k, v in proposed_value.items()}
        normalized_value["topic_id"] = resolved_topic[:500]
        # The verified quote travels with every record so the reviewer sees it.
        refs = [{"kind": "conversation_source", "source_id": source_id,
                 "author_role": source["author_role"], "session_id": source.get("session_id"),
                 "text": evidence_text[:EXTRACTION_QUOTE_CHARS]}]
        if category == "error_pattern":
            error_tag = proposed_value.get("error_tag")
            if not isinstance(error_tag, str) or not error_tag.strip():
                warnings.append(_warning("invalid_proposed_value", source_id=source_id))
                continue
            extra = raw.get("supporting_evidence")
            extra_id = extra.get("source_id") if isinstance(extra, dict) else None
            extra_quote = extra.get("evidence_text") if isinstance(extra, dict) else None
            supporting = None
            if isinstance(extra_id, str):
                supporting = (sources_by_id.get(extra_id) if extra_id in chunk_source_ids
                              else earlier_student_sources.get(extra_id))
            if (source["author_role"] != "student" or source.get("superseded_by")
                    or not supporting or source_id == extra_id
                    or supporting["author_role"] != "student" or supporting.get("superseded_by")
                    or (extra_id in chunk_source_ids
                        and not _source_belongs_to_session(supporting, sources_by_id, session_id))
                    or not _find_literal_evidence(extra_quote, supporting["text"])):
                warnings.append(_warning("error_pattern_requires_two_student_quotes", source_id=source_id))
                continue
            if (not _is_error_quote(evidence_text) or not _is_error_quote(extra_quote)
                    or _quote_identity(evidence_text) == _quote_identity(extra_quote)):
                warnings.append(_warning("error_pattern_weak_quotes", source_id=source_id))
                continue
            refs.append({"kind": "conversation_source", "source_id": extra_id,
                         "author_role": supporting["author_role"], "session_id": supporting.get("session_id"),
                         "text": extra_quote[:EXTRACTION_QUOTE_CHARS]})
        key = json.dumps({"category": category, "value": normalized_value}, ensure_ascii=False,
                         sort_keys=True)
        if key in seen_candidates:
            continue
        seen_candidates.add(key)
        candidates.append({"category": category,
                           "proposed_value": normalized_value,
                           "source_id": source_id,
                           "source_refs": refs})
    return changes, candidates, warnings
