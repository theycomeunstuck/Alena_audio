"""Contract-level unit tests for the unified memory backend (client A).

These run without PostgreSQL: pure validation, projection and rendering
logic. Real-database behavior lives in test_unified_memory_postgres.py.
"""
import json

import pytest

from local_app.unified_memory import (
    UnifiedMemoryConflict,
    UnifiedMemoryValidationError,
    _candidate_public,
    _change_public,
)
from local_app.unified_memory_processing import (
    EXTRACT_SCHEMA,
    SUMMARY_CHUNK_SCHEMA,
    normalize_chunk_summary,
    reduce_chunk_summaries,
    source_fingerprint,
    summarize_text,
    validate_extraction,
)
from local_app.unified_memory_store import parse_answer_sections, redact_lesson_text

SOURCE = {"source_id": "src-1", "author_role": "student", "text": "Я люблю Minecraft и хочу задачу про роботов.",
          "session_id": "sess-1", "delivery_status": "completed"}
CHUNK = {"chunk_id": "chunk-1", "source_ids": ["src-1"]}
SOURCES_BY_ID = {"src-1": SOURCE}


def extract(payload):
    return validate_extraction(payload, CHUNK, SOURCES_BY_ID)


def test_summary_chunk_schema_is_strict():
    assert SUMMARY_CHUNK_SCHEMA["additionalProperties"] is False
    assert set(SUMMARY_CHUNK_SCHEMA["required"]) == {"studied", "achieved", "repeat", "next_step"}
    assert EXTRACT_SCHEMA["additionalProperties"] is False


def test_summarize_text_uses_the_four_lesson_agent_headings():
    text = summarize_text({"studied": ["Дроби"], "achieved": ["Решил две задачи"],
                           "repeat": ["Кратное сравнение"], "next_step": ["Потренировать деление"]})
    assert text.splitlines()[0] == "Что изучали"
    assert "Что получилось" in text
    assert "Что стоит повторить" in text
    assert "Следующий шаг" in text


def test_reduce_merge_is_deterministic_and_bounded():
    merged = reduce_chunk_summaries([
        normalize_chunk_summary({"studied": ["A", "A"], "achieved": ["B"], "repeat": [], "next_step": ["N"]}),
        normalize_chunk_summary({"studied": ["A", "C"], "achieved": [], "repeat": ["R"], "next_step": ["N"]}),
    ])
    assert merged["studied"] == ["A", "C"]
    assert merged["achieved"] == ["B"]
    assert merged["repeat"] == ["R"]
    assert merged["next_step"] == ["N"]
    long = normalize_chunk_summary({key: [f"item-{index}" for index in range(50)] for key in
                                    ("studied", "achieved", "repeat", "next_step")})
    assert all(len(long[key]) <= 30 for key in long)


def test_source_fingerprint_is_order_and_content_bound():
    first = [dict(SOURCE), {**SOURCE, "source_id": "src-2"}]
    second = [{**SOURCE, "source_id": "src-2"}, dict(SOURCE)]
    assert source_fingerprint(first) != source_fingerprint(second)
    assert source_fingerprint(first) == source_fingerprint([dict(SOURCE), {**SOURCE, "source_id": "src-2"}])
    assert source_fingerprint([SOURCE]) != source_fingerprint([{**SOURCE, "text": "changed"}])


def test_explicit_durable_preference_applies_with_literal_evidence():
    changes, candidates, warnings = extract({"changes": [{
        "category": "interest", "operation": "add", "value": "Minecraft",
        "scope": "durable", "explicit_durable": True, "source_id": "src-1",
        "evidence_text": "Я люблю Minecraft"}], "candidates": []})
    assert warnings == [] and candidates == []
    assert changes == [{"category": "interest", "operation": "add", "value": "Minecraft",
                        "scope": "durable", "status": "applied", "explicit_durable": True,
                        "source_id": "src-1",
                        "evidence": [{"source_id": "src-1", "text": "Я люблю Minecraft"}],
                        "source_refs": [{"kind": "conversation_source", "source_id": "src-1",
                                         "author_role": "student", "session_id": "sess-1",
                                         "text": "Я люблю Minecraft"}]}]


def test_temporary_scope_and_ambiguous_non_explicit_claims_stay_out_of_durable_state():
    # Session-scoped claims are recorded nowhere durable: temporary requests
    # belong to session state that the application layer owns.
    changes, _, warnings = extract({"changes": [{
        "category": "interest", "operation": "add", "value": "задача про роботов",
        "scope": "session", "explicit_durable": True, "source_id": "src-1",
        "evidence_text": "хочу задачу про роботов"}], "candidates": []})
    assert changes == [] and any(w["code"] == "session_scope_not_durable" for w in warnings)
    # Non-explicit durable claim stays a proposal for teacher review.
    changes, _, _ = extract({"changes": [{
        "category": "preference", "operation": "add", "value": "решает в уме",
        "scope": "durable", "explicit_durable": False, "source_id": "src-1",
        "evidence_text": "Я люблю Minecraft"}], "candidates": []})
    assert changes[0]["status"] == "proposed" and changes[0]["explicit_durable"] is False


def test_explicit_durable_demotes_weak_evidence_to_proposed():
    # One-letter evidence must never auto-apply; keep as proposed for review.
    changes, _, warnings = extract({"changes": [{
        "category": "interest", "operation": "add", "value": "Minecraft",
        "scope": "durable", "explicit_durable": True, "source_id": "src-1",
        "evidence_text": "Я"}], "candidates": []})
    assert len(changes) == 1
    assert changes[0]["status"] == "proposed" and changes[0]["explicit_durable"] is True
    assert any(w["code"] == "weak_evidence" for w in warnings)

    # Single short word (< 3 words and < 12 non-space chars) is also weak.
    source = {**SOURCE, "text": "У меня есть хомяк."}
    changes, _, warnings = validate_extraction({"changes": [{
        "category": "interest", "operation": "add", "value": "хомяки",
        "scope": "durable", "explicit_durable": True, "source_id": source["source_id"],
        "evidence_text": "хомяк"}]}, {"source_ids": [source["source_id"]]},
        {source["source_id"]: source})
    assert len(changes) == 1
    assert changes[0]["status"] == "proposed"
    assert any(w["code"] == "weak_evidence" for w in warnings)


def test_explicit_durable_demotes_value_not_in_evidence_to_proposed():
    quote = "мне больше всего нравятся задачи про футбол"
    source = {**SOURCE, "text": quote}
    chunk = {"source_ids": [source["source_id"]]}
    sources = {source["source_id"]: source}

    for bad_value in ("любит шахматы", "задачи про шахматы", "бег", "не футбол"):
        changes, _, warnings = validate_extraction({"changes": [{
            "category": "interest", "operation": "add", "value": bad_value,
            "scope": "durable", "explicit_durable": True,
            "source_id": source["source_id"], "evidence_text": quote}]}, chunk, sources)
        assert len(changes) == 1, bad_value
        assert changes[0]["status"] == "proposed", bad_value
        assert changes[0]["explicit_durable"] is True
        assert any(w["code"] == "value_not_in_evidence" for w in warnings), bad_value


def test_explicit_durable_applies_when_evidence_is_meaningful_and_supports_value():
    quote = "мне больше всего нравятся задачи про футбол"
    source = {**SOURCE, "text": quote}
    changes, candidates, warnings = validate_extraction({"changes": [{
        "category": "interest", "operation": "add", "value": "задачи про футбол",
        "scope": "durable", "explicit_durable": True,
        "source_id": source["source_id"], "evidence_text": quote}]},
        {"source_ids": [source["source_id"]]}, {source["source_id"]: source})
    assert warnings == [] and candidates == []
    assert len(changes) == 1 and changes[0]["status"] == "applied"

    # Inflected Russian stems and ё/е normalization match across value and quote.
    yo_quote = "живет вертолёт, а ещё хомяк!"
    yo_source = {**SOURCE, "text": "У меня дома живет вертолёт, а ещё хомяк!"}
    changes, _, warnings = validate_extraction({"changes": [{
        "category": "interest", "operation": "add", "value": "вертолеты и хомяки",
        "scope": "durable", "explicit_durable": True,
        "source_id": yo_source["source_id"], "evidence_text": yo_quote}]},
        {"source_ids": [yo_source["source_id"]]}, {yo_source["source_id"]: yo_source})
    assert warnings == []
    assert len(changes) == 1 and changes[0]["status"] == "applied"

    # Short 1-word value (< 4 chars) still passes when supported by a meaningful quote.
    cat_source = {**SOURCE, "text": "У меня дома живет рыжий кот."}
    changes, _, warnings = validate_extraction({"changes": [{
        "category": "interest", "operation": "add", "value": "кот",
        "scope": "durable", "explicit_durable": True,
        "source_id": cat_source["source_id"], "evidence_text": "дома живет рыжий кот"}]},
        {"source_ids": [cat_source["source_id"]]}, {cat_source["source_id"]: cat_source})
    assert warnings == []
    assert len(changes) == 1 and changes[0]["status"] == "applied"


def test_non_explicit_and_session_claims_keep_existing_behavior_with_weak_evidence():
    changes, _, warnings = extract({"changes": [{
        "category": "preference", "operation": "add", "value": "решает в уме",
        "scope": "durable", "explicit_durable": False, "source_id": "src-1",
        "evidence_text": "Я"}], "candidates": []})
    assert warnings == []
    assert len(changes) == 1 and changes[0]["status"] == "proposed"

    changes, _, warnings = extract({"changes": [{
        "category": "interest", "operation": "add", "value": "шахматы",
        "scope": "session", "explicit_durable": True, "source_id": "src-1",
        "evidence_text": "Я"}], "candidates": []})
    assert changes == []
    assert [w["code"] for w in warnings] == ["session_scope_not_durable"]


def test_extraction_prompt_carries_the_required_negative_examples():
    """Semantic filtering is the prompt's job; it must name every required negative."""
    from local_app.unified_memory import _PROMPT_DIR, _PROMPT_FILES
    from local_app.unified_memory_processing import EXTRACT_PROMPT
    prompt = (_PROMPT_DIR / _PROMPT_FILES[EXTRACT_PROMPT]).read_text(encoding="utf-8")
    for needle in ("request for today", "hypothetical", "assistant suggestion",
                   "change of interest", "story prohibition", "not sure", "Never include"):
        assert needle in prompt, needle


def test_fabricated_evidence_is_discarded():
    changes, candidates, warnings = extract({"changes": [{
        "category": "interest", "operation": "add", "value": "космос",
        "scope": "durable", "explicit_durable": True, "source_id": "src-1",
        "evidence_text": "Я обожаю космос"}], "candidates": [{
            "category": "knowledge_observation", "proposed_value": {"topic_id": "math.g3", "note": "считает быстро"},
            "source_id": "src-1", "evidence_text": "Этого текста нет в источнике"}]})
    assert changes == [] and candidates == []
    assert {warning["code"] for warning in warnings} == {"evidence_not_literal"}


def test_unavailable_or_cross_chunk_sources_are_discarded():
    changes, _, warnings = extract({"changes": [{
        "category": "interest", "operation": "add", "value": "хомяки",
        "scope": "durable", "explicit_durable": True, "source_id": "src-other",
        "evidence_text": "хомяки"}], "candidates": []})
    assert changes == [] and any(w["code"] == "unavailable_source" for w in warnings)


def test_assistant_suggestion_cannot_be_applied_as_a_durable_interest():
    suggestion = "Если бы ты создавала свой графический роман..."
    source = {**SOURCE, "author_role": "assistant", "text": suggestion}
    changes, _, warnings = validate_extraction({"changes": [{
        "category": "interest", "operation": "add", "value": "создание графических романов",
        "scope": "durable", "explicit_durable": True, "source_id": source["source_id"],
        "evidence_text": suggestion}]}, {"source_ids": [source["source_id"]]}, {source["source_id"]: source})
    assert changes == []
    assert [warning["code"] for warning in warnings] == ["personal_evidence_not_student"]


def test_numeric_academic_proposals_are_never_stored():
    _, candidates, warnings = extract({"changes": [], "candidates": [{
        "category": "knowledge_observation",
        "proposed_value": {"topic_id": "math.g3", "mastery": 0.8, "note": "считает быстро"},
        "source_id": "src-1", "evidence_text": "Minecraft"}]})
    assert candidates == [] and any(w["code"] == "numeric_proposal_discarded" for w in warnings)


def test_text_academic_candidate_is_kept_with_provenance():
    student_source = {**SOURCE, "text": "Я сложил знаменатели и получил три десятых."}
    supporting = {**SOURCE, "source_id": "src-2", "text": "Я сложил знаменатели ещё раз."}
    _, candidates, warnings = validate_extraction({"changes": [], "candidates": [{
        "category": "error_pattern",
        "proposed_value": {"error_tag": "складывает знаменатели", "topic_id": "math.g3",
                           "note": "При сложении дробей."},
        "source_id": "src-1", "evidence_text": student_source["text"],
        "supporting_evidence": {"source_id": "src-2", "evidence_text": supporting["text"]}}]},
        {"source_ids": ["src-1", "src-2"]}, {"src-1": student_source, "src-2": supporting},
        session_id="sess-1", session_topic="math.g3")
    assert warnings == []
    assert candidates[0]["category"] == "error_pattern"
    assert candidates[0]["source_refs"][0]["source_id"] == "src-1"
    assert candidates[0]["source_refs"][1]["text"] == supporting["text"]
    assert "mastery" not in json.dumps(candidates)


def test_academic_candidate_topic_validation_and_rewrite():
    catalog = {
        "math.g4.fractions.numerator_denominator": {
            "id": "math.g4.fractions.numerator_denominator",
            "title_ru": "Дробь, числитель и знаменатель",
            "synonyms": ["math.fractions.numerator_denominator", "части дроби"],
        },
        "math.g3.numbers": {"id": "math.g3.numbers", "title_ru": "Числа и операции"},
    }
    session_topic = "math.g4.fractions.numerator_denominator"

    # Matching session topic is kept unchanged.
    _, kept, warnings = validate_extraction(
        {"changes": [], "candidates": [{
            "category": "learning_goal",
            "proposed_value": {"topic_id": session_topic, "note": "понять знаменатель"},
            "source_id": "src-1", "evidence_text": "Minecraft"}]},
        CHUNK, SOURCES_BY_ID, session_id="sess-1", session_topic=session_topic, catalog=catalog)
    assert warnings == [] and len(kept) == 1
    assert kept[0]["proposed_value"]["topic_id"] == session_topic

    # Omitted, empty, "general", or unique catalog synonym rewrites unambiguously to session topic.
    for raw_value in (
        {"note": "без темы"},
        {"topic_id": "", "note": "пустая тема"},
        {"topic_id": "general", "note": "общая тема"},
        {"topic_id": "math.fractions.numerator_denominator", "note": "синоним"},
    ):
        _, rewritten, warnings = validate_extraction(
            {"changes": [], "candidates": [{
                "category": "knowledge_observation",
                "proposed_value": raw_value,
                "source_id": "src-1", "evidence_text": "Minecraft"}]},
            CHUNK, SOURCES_BY_ID, session_id="sess-1", session_topic=session_topic, catalog=catalog)
        assert warnings == [], raw_value
        assert len(rewritten) == 1 and rewritten[0]["proposed_value"]["topic_id"] == session_topic

    # Invented or conflicting catalog topics are dropped with candidate_topic_invalid.
    for bad_topic in ("fractions_addition", "math.g3.numbers"):
        _, dropped, warnings = validate_extraction(
            {"changes": [], "candidates": [{
                "category": "learning_goal",
                "proposed_value": {"topic_id": bad_topic, "note": "неверная тема"},
                "source_id": "src-1", "evidence_text": "Minecraft"}]},
            CHUNK, SOURCES_BY_ID, session_id="sess-1", session_topic=session_topic, catalog=catalog)
        assert dropped == []
        assert [w["code"] for w in warnings] == ["candidate_topic_invalid"], bad_topic

    # When the session has no specific topic (None or "general"), only known catalog topics survive.
    for no_topic in (None, "", "general"):
        _, ok_cat, warnings = validate_extraction(
            {"changes": [], "candidates": [{
                "category": "knowledge_observation",
                "proposed_value": {"topic_id": "math.g4.fractions.numerator_denominator", "note": "знает"},
                "source_id": "src-1", "evidence_text": "Minecraft"}]},
            CHUNK, SOURCES_BY_ID, session_id="sess-1", session_topic=no_topic, catalog=catalog)
        assert warnings == [] and len(ok_cat) == 1
        for bad in ("fractions_addition", "general", ""):
            _, rejected, warnings = validate_extraction(
                {"changes": [], "candidates": [{
                    "category": "learning_goal",
                    "proposed_value": {"topic_id": bad, "note": "выдуманная"},
                    "source_id": "src-1", "evidence_text": "Minecraft"}]},
                CHUNK, SOURCES_BY_ID, session_id="sess-1", session_topic=no_topic, catalog=catalog)
            assert rejected == []
            assert [w["code"] for w in warnings] == ["candidate_topic_invalid"]


def test_academic_candidate_author_and_session_validation():
    catalog = {"math.g4.fractions.numerator_denominator": {"id": "math.g4.fractions.numerator_denominator"}}
    topic = "math.g4.fractions.numerator_denominator"
    sources = {
        "s-student": {"source_id": "s-student", "author_role": "student", "session_id": "sess-1",
                      "text": "Я путаю числитель и знаменатель."},
        "s-assist": {"source_id": "s-assist", "author_role": "assistant", "session_id": "sess-1",
                     "text": "Ученик путает числитель и знаменатель."},
        "s-teacher-ok": {"source_id": "s-teacher-ok", "author_role": "teacher", "approved": True,
                         "session_id": "sess-1", "text": "Заметка: путает числитель."},
        "s-teacher-draft": {"source_id": "s-teacher-draft", "author_role": "teacher", "approved": False,
                            "session_id": "sess-1", "text": "Черновик заметки про числитель."},
        "s-corr-ok": {"source_id": "s-corr-ok", "author_role": "teacher", "approved": True,
                      "session_id": None, "corrects_source_id": "s-student",
                      "text": "Правка учителя: путает числитель."},
        "s-other-sess": {"source_id": "s-other-sess", "author_role": "student", "session_id": "sess-2",
                         "text": "Другая сессия про числитель."},
        "s-standalone-teacher": {"source_id": "s-standalone-teacher", "author_role": "teacher",
                                 "approved": True, "session_id": None,
                                 "text": "Сторонняя заметка про числитель."},
    }
    chunk = {"chunk_id": "chunk-1", "source_ids": list(sources)}

    for bad_id in ("s-assist", "s-teacher-draft", "s-other-sess", "s-standalone-teacher"):
        _, candidates, warnings = validate_extraction(
            {"changes": [], "candidates": [{
                "category": "knowledge_observation",
                "proposed_value": {"error_tag": "ошибка", "topic_id": topic, "note": "проверка"},
                "source_id": bad_id, "evidence_text": "числитель"}]},
            chunk, sources, session_id="sess-1", session_topic=topic, catalog=catalog)
        assert candidates == [], bad_id
        assert [w["code"] for w in warnings] == ["candidate_evidence_not_learner"], bad_id

    for ok_id in ("s-student", "s-teacher-ok", "s-corr-ok"):
        _, candidates, warnings = validate_extraction(
            {"changes": [], "candidates": [{
                "category": "knowledge_observation",
                "proposed_value": {"error_tag": "ошибка", "topic_id": topic, "note": "проверка"},
                "source_id": ok_id, "evidence_text": "числитель"}]},
            chunk, sources, session_id="sess-1", session_topic=topic, catalog=catalog)
        assert warnings == [], ok_id
        assert len(candidates) == 1 and candidates[0]["source_id"] == ok_id


@pytest.mark.parametrize("support,extra_role,extra_superseded", [
    (None, "student", False),
    ({"source_id": "src-1", "evidence_text": "Minecraft"}, "student", False),
    ({"source_id": "src-2", "evidence_text": "выдуманный текст"}, "student", False),
    ({"source_id": "src-2", "evidence_text": "Сложил знаменатели"}, "assistant", False),
    ({"source_id": "src-2", "evidence_text": "Сложил знаменатели"}, "teacher", False),
    ({"source_id": "src-2", "evidence_text": "Сложил знаменатели"}, "student", True),
    ({"source_id": "unavailable", "evidence_text": "Сложил знаменатели"}, "student", False),
])
def test_error_pattern_requires_two_distinct_literal_student_quotes(support, extra_role, extra_superseded):
    source = {**SOURCE, "text": "Сложил знаменатели."}
    earlier = {**source, "source_id": "src-2", "session_id": "earlier", "author_role": extra_role,
               "superseded_by": "correction" if extra_superseded else None}
    _, candidates, warnings = validate_extraction(
        {"changes": [], "candidates": [{
            "category": "error_pattern", "source_id": "src-1", "evidence_text": source["text"],
            "proposed_value": {"topic_id": "math.g3", "error_tag": "складывает знаменатели"},
            "supporting_evidence": support,
        }]}, CHUNK, {"src-1": source}, session_id="sess-1", session_topic="math.g3",
        earlier_student_sources={"src-2": earlier})
    assert candidates == []
    assert [warning["code"] for warning in warnings] == ["error_pattern_requires_two_student_quotes"]


def test_processing_result_student_projection_omits_teacher_only_data():
    from local_app.unified_memory import UnifiedMemoryService

    class ProjectionStore:
        def get_account(self, account_id):
            return {
                "teacher-1": {"id": "teacher-1", "role": "teacher", "active": True},
                "student-1": {"id": "student-1", "role": "student", "active": True},
            }.get(account_id)

        def authorize_learner_access(self, actor_id, learner_id):
            return learner_id == "learner-1"

        def get_learning_session(self, session_id, learner_id=None):
            if session_id == "sess-student":
                return {"id": "sess-student", "learner_id": "learner-1", "actor_id": "student-1"}
            if session_id == "sess-teacher":
                return {"id": "sess-teacher", "learner_id": "learner-1", "actor_id": "teacher-1"}
            return None

        def latest_unified_run(self, learner_id, session_id):
            return {
                "id": "run-1", "status": "completed", "provisional": False,
                "source_fingerprint": "fp-1", "prompt_recipe": "unified_memory_v1:abc",
                "model_identity": "fake@sha256:0",
                "summary": {"summary_id": "sum-1", "text": "Что изучали\n- Дроби", "source_refs": []},
                "coverage": {"chunk_ids": ["c1"]}, "warnings": [],
            }

        def list_personal_changes(self, learner_id):
            return [{"id": "chg-1", "run_id": "run-1", "session_id": "sess-student",
                     "category": "interest", "operation": "add", "value": "футбол",
                     "scope": "durable", "status": "proposed", "explicit_durable": False,
                     "evidence": [{"source_id": "s1", "text": "секретная цитата"}],
                     "source_refs": [{"source_id": "s1"}], "decided_by": "teacher-1"}]

        def list_academic_candidates(self, learner_id):
            return [{"id": "cand-1", "run_id": "run-1", "session_id": "sess-student",
                     "category": "learning_goal",
                     "proposed_value": {"topic_id": "math.g4.fractions.numerator_denominator",
                                        "note": "teacher candidate"},
                     "source_refs": [{"source_id": "s1"}], "status": "pending",
                     "decided_by": None, "decision_note": None}]

    service = UnifiedMemoryService(ProjectionStore(), runtime=None)
    teacher_view = service.processing_result("learner-1", "teacher-1", "sess-student")
    assert teacher_view["summary"]["text"] == "Что изучали\n- Дроби"
    assert len(teacher_view["academic_candidates"]) == 1
    assert len(teacher_view["personal_changes"]) == 1
    assert teacher_view["personal_changes"][0]["evidence"]

    student_view = service.processing_result("learner-1", "student-1", "sess-student")
    assert student_view["available"] is True and student_view["status"] == "completed"
    assert student_view["summary"]["text"] == "Что изучали\n- Дроби"
    assert "academic_candidates" not in student_view
    assert "personal_changes" not in student_view
    assert "секретная цитата" not in json.dumps(student_view, ensure_ascii=False)
    assert "teacher candidate" not in json.dumps(student_view, ensure_ascii=False)

    with pytest.raises(PermissionError):
        service.processing_result("learner-1", "student-1", "sess-teacher")


def test_change_and_candidate_public_projections_keep_provenance():
    change = {"id": "11111111-1111-1111-1111-111111111111", "category": "interest",
              "operation": "add", "value": "Minecraft", "scope": "durable", "status": "applied",
              "explicit_durable": True, "source_refs": [{"kind": "conversation_source"}],
              "evidence": [], "session_id": None, "run_id": None, "created_at": None,
              "decided_by": None}
    public = _change_public(change)
    assert public["change_id"] == change["id"] and public["status"] == "applied"
    candidate = {"id": "22222222-2222-2222-2222-222222222222", "category": "learning_goal",
                 "proposed_value": '{"topic_id": "math.g3"}', "source_refs": "[]",
                 "status": "pending", "session_id": None, "run_id": None, "created_at": None,
                 "decided_by": None, "decision_note": None}
    public = _candidate_public(candidate)
    assert public["proposed_value"] == {"topic_id": "math.g3"} and public["status"] == "pending"


def test_answer_section_parsing_is_defensive_and_redaction_is_exact():
    text = "# Занятие\nПлан урока.\n## Ответы\n1) 5\n2) 7\n## Ход занятия\nПродолжаем."
    sections = parse_answer_sections(text)
    assert [section["heading"] for section in sections] == ["Ответы"]
    redacted, removed = redact_lesson_text(text, sections)
    assert removed and "1) 5" not in redacted and "Ход занятия" in redacted
    # No answer headings: text stays byte-identical.
    plain = "# Занятие\nНет ответов здесь."
    assert parse_answer_sections(plain) == []
    assert redact_lesson_text(plain, [])[0] == plain
    # Malformed stored spans never corrupt the text.
    redacted, removed = redact_lesson_text(text, [{"heading": "x", "start": 5, "end": 3},
                                                  {"heading": "y", "start": 10 ** 9, "end": 10 ** 9 + 1}])
    assert removed is False


def test_nested_answer_headings_redact_to_same_or_higher_heading_with_crlf():
    from local_app.lesson_agent.guided import student_lesson_content

    visible = ["# Урок", "Введение", "", "## Практика", "Упражнение", "### Проверка",
               "Вопрос", "# Следующая тема", "Новый материал", "## Заключение", "Итоги"]
    text = "\r\n".join(visible[:3] + [
        "## Ответы", "секрет", "### Ответ", "секрет 2", "#### Подсказка", "секрет 3",
    ] + visible[3:7] + [
        "#### Ключ", "секрет 4", "##### Детали", "секрет 5",
    ] + visible[7:9] + ["### Answer", "секрет 6"] + visible[9:] + [
        "# Решение", "секрет 7", "## Практика", "секрет 8",
    ])
    expected = "\r\n".join(visible) + "\r\n"
    assert redact_lesson_text(text, parse_answer_sections(text)) == (expected, True)
    assert student_lesson_content(text) == expected


def test_service_error_types_exist_for_b_mapping():
    assert issubclass(UnifiedMemoryValidationError, ValueError)
    assert issubclass(UnifiedMemoryConflict, RuntimeError)


def test_service_rejects_instantiation_time_model_work():
    """Import-time side effects would violate the frozen contract."""
    import local_app.unified_memory as module
    import inspect
    source = inspect.getsource(module)
    assert "Store(" not in source.split("class UnifiedMemoryService")[0]
