"""Facts about a child stay true: negation, replacement, error evidence (F4).

Pure validation and replay tests: no PostgreSQL and no model.
"""
import pytest

from local_app.unified_memory_processing import validate_extraction
from local_app.unified_memory_profile import replay_personal_changes

EMPTY_PROFILE = {"interests": [], "avoided_interests": [], "preferences": []}


def student(source_id, text, **extra):
    return {"source_id": source_id, "author_role": "student", "text": text,
            "session_id": "sess-1", **extra}


def change(category, operation, value, quote, source_id="s1", scope="durable"):
    return {"category": category, "operation": operation, "value": value, "scope": scope,
            "explicit_durable": True, "source_id": source_id, "evidence_text": quote}


def validate(text, *changes, saved_facts=None, **source_extra):
    source = student("s1", text, **source_extra)
    options = {} if saved_facts is None else {"saved_facts": saved_facts}
    accepted, _, warnings = validate_extraction(
        {"changes": list(changes), "candidates": []}, {"source_ids": ["s1"]}, {"s1": source},
        **options)
    return accepted, [warning["code"] for warning in warnings]


# ----------------------------------------------------------- M4 auto-apply guard
@pytest.mark.parametrize("quote", [
    "Сегодня не хочу примеры про динозавров",
    # The model may cut the negation out of its quote; the sentence still counts.
    "примеры про динозавров",
])
@pytest.mark.parametrize("category,operation", [
    ("interest", "add"), ("interest", "update"), ("interest", "remove"),
    ("avoided_interest", "add"),
])
def test_todays_refusal_never_auto_applies(quote, category, operation):
    changes, codes = validate("Сегодня не хочу примеры про динозавров",
                              change(category, operation, "динозавры", quote))
    assert [item["status"] for item in changes] == ["proposed"]
    assert "negated_or_temporary_evidence" in codes


@pytest.mark.parametrize("text", [
    "Мне больше не нравятся задачи про динозавров.",
    "Мне надоели задачи про динозавров.",
    "Нет, задачи про динозавров мне скучны.",
    "Пока давай без задач про динозавров.",
    "Сейчас мне интересны задачи про динозавров.",
    "Я ненавижу задачи про динозавров.",
    "Раньше мне нравились задачи про динозавров.",
])
def test_negated_or_temporary_sentence_is_only_a_proposal(text):
    changes, codes = validate(text, change("interest", "add", "задачи про динозавров", text))
    assert [item["status"] for item in changes] == ["proposed"]
    assert "negated_or_temporary_evidence" in codes


@pytest.mark.parametrize("text,value", [
    ("Мне давно нравятся задачи про динозавров.", "динозавры"),
    ("Я по-прежнему люблю задачи про динозавров.", "задачи про динозавров"),
    ("Роботы мне надоели. Зато я люблю задачи про космос.", "задачи про космос"),
    ("Объясняй мне очень подробно, по шагам.", "объяснять подробно по шагам"),
])
def test_clean_statement_still_auto_applies(text, value):
    changes, codes = validate(text, change("interest", "add", value, text))
    assert [item["status"] for item in changes] == ["applied"], codes


def test_negation_is_expected_for_an_avoided_interest_and_a_withdrawal():
    text = "Я не люблю задачи про пауков."
    changes, _ = validate(text, change("avoided_interest", "add", "пауки", text))
    assert changes[0]["status"] == "applied"
    text = "Мне больше не нравятся задачи про роботов."
    changes, _ = validate(text, change("interest", "remove", "роботы", text))
    assert changes[0]["status"] == "applied"


@pytest.mark.parametrize("text,quote,value,code", [
    # A quote that stops inside a word is not a literal quote of the words.
    ("Я люблю задачи про динозавров", "Я люблю задачи про дино", "дино",
     "evidence_not_whole_words"),
    # A shared prefix is not the same word.
    ("Я очень люблю долгие прогулки", "люблю долгие прогулки", "программирование",
     "value_not_in_evidence"),
    ("Это дом, в котором мы живём", "дом, в котором мы живём", "кот",
     "value_not_in_evidence"),
])
def test_prefixes_are_not_evidence(text, quote, value, code):
    changes, codes = validate(text, change("interest", "add", value, quote))
    assert [item["status"] for item in changes] == ["proposed"]
    assert code in codes


def test_superseded_source_never_auto_applies():
    text = "Мне очень нравятся задачи про футбол."
    changes, codes = validate(text, change("interest", "add", "футбол", text),
                              superseded_by="correction-1")
    assert changes[0]["status"] == "proposed" and "superseded_source" in codes


def test_paraphrased_interest_evidence_is_replaced_with_the_literal_clause():
    clause = "Мне нравятся хоккей, ракеты и динозавры"
    text = f"Сегодня я закончил урок. {clause}; урок пройдён."
    values = ("ХОККЕЙ", "ракеты", "динозавры")
    changes, codes = validate(text, *(change("interest", "add", value, f"Я люблю {value}")
                                     for value in values))
    assert not codes
    assert [item["value"] for item in changes] == list(values)
    for item in changes:
        assert item["status"] == "applied"
        assert item["evidence"] == [{"source_id": "s1", "text": clause}]
        assert item["source_refs"][0]["text"] == clause


@pytest.mark.parametrize("value", ["космос", "ракет", "динозавры хоккей"])
def test_paraphrased_evidence_requires_the_literal_value_as_whole_words(value):
    changes, codes = validate("Мне нравятся хоккей, ракеты и динозавры",
                              change("interest", "add", value, f"Я люблю {value}"))
    assert changes == []
    assert codes == ["evidence_not_literal"]


@pytest.mark.parametrize("text,expected_warning", [
    ("Сегодня мне нравятся хоккей, ракеты и динозавры", "negated_or_temporary_evidence"),
    ("Мне не нравятся хоккей, ракеты и динозавры", "negated_or_temporary_evidence"),
    ("Хоккей; мне нравятся ракеты и динозавры", "weak_evidence"),
])
def test_recovered_clause_obeys_the_auto_apply_guards(text, expected_warning):
    changes, codes = validate(text, change("interest", "add", "хоккей", "Я люблю хоккей"))
    assert [item["status"] for item in changes] == ["proposed"]
    assert codes == [expected_warning]


# ------------------------------------------------------- M4 error pattern quotes
def error_pattern(first, second):
    sources = {"s1": student("s1", first), "s2": student("s2", second)}
    _, candidates, warnings = validate_extraction(
        {"changes": [], "candidates": [{
            "category": "error_pattern", "source_id": "s1", "evidence_text": first,
            "proposed_value": {"topic_id": "math.g3", "error_tag": "складывает знаменатели"},
            "supporting_evidence": {"source_id": "s2", "evidence_text": second}}]},
        {"source_ids": ["s1", "s2"]}, sources, session_id="sess-1", session_topic="math.g3")
    return candidates, [warning["code"] for warning in warnings]


@pytest.mark.parametrize("first,second", [
    ("Да", "Нет"),
    ("Ну да, вот так", "Нет, это не так"),
    ("Не знаю", "Складываю знаменатели у дробей"),
    ("2/5 + 1/5 = 3/10", "3/10"),
    ("2/5 + 1/5 = 3/10", "2/5 + 1/5 = 3/10?"),
    ("Складываю знаменатели", "складываю  знаменатели!"),
])
def test_empty_or_repeated_quotes_do_not_make_an_error_pattern(first, second):
    candidates, codes = error_pattern(first, second)
    assert candidates == []
    assert codes == ["error_pattern_weak_quotes"]


@pytest.mark.parametrize("first,second", [
    ("А 2/5 + 1/5 тогда будет 3/10?", "3/8 + 2/8 = 5/16?"),
    ("range(n) включает n", "list(range(k)) тоже включает k"),
    ("Складываю знаменатели у дробей", "Опять сложил нижние числа"),
    ("3 + 2 = 6", "3 - 2 = 6"),
])
def test_two_informative_quotes_make_an_error_pattern(first, second):
    candidates, codes = error_pattern(first, second)
    assert [candidate["category"] for candidate in candidates] == ["error_pattern"], codes


# ------------------------------------------------------- M5 one replacement
OLD = "подробное объяснение"
NEW = "короткие подсказки"
SAVED = {"preference": [OLD]}


def replacement(text, new_value=NEW, old_value=OLD):
    return validate(text,
                    change("preference", "add", new_value, text),
                    change("preference", "remove", old_value, text),
                    saved_facts=SAVED)


def replacement_ids(changes):
    return {item["source_refs"][0].get("replacement_id") for item in changes}


def test_replacement_pair_applies_together():
    changes, codes = replacement("Теперь мне больше нравятся короткие подсказки.")
    assert [(item["operation"], item["status"]) for item in changes] == [
        ("remove", "applied"), ("add", "applied")], codes
    shared = replacement_ids(changes)
    assert len(shared) == 1 and None not in shared
    assert {item["replacement_id"] for item in changes} == shared


@pytest.mark.parametrize("text,new_value,old_value", [
    # The new value is hedged.
    ("Сегодня мне нравятся короткие подсказки.", NEW, OLD),
    # The new value is not what the child said.
    ("Теперь мне больше нравятся короткие подсказки.", "задачи про космос", OLD),
    # The withdrawn value is neither saved nor in the quote.
    ("Теперь мне больше нравятся короткие подсказки.", NEW, "рисунки"),
])
def test_replacement_pair_is_proposed_together(text, new_value, old_value):
    changes, _ = replacement(text, new_value, old_value)
    assert sorted((item["operation"], item["status"]) for item in changes) == [
        ("add", "proposed"), ("remove", "proposed")]
    assert len(replacement_ids(changes)) == 1


def test_half_of_a_replacement_is_never_applied():
    text = "Теперь мне больше нравятся короткие подсказки."
    changes, codes = validate(text, change("preference", "add", NEW, text),
                              change("preference", "remove", OLD, "этого текста нет"),
                              saved_facts=SAVED)
    assert [(item["operation"], item["status"]) for item in changes] == [("add", "proposed")]
    assert "replacement_incomplete" in codes


def test_unrelated_categories_and_sources_are_not_paired():
    text = "Мне больше не нравятся роботы. Теперь хочу короткие подсказки."
    changes, _ = validate(text, change("interest", "remove", "роботы", text),
                          change("preference", "add", NEW, text))
    assert replacement_ids(changes) == {None}
    assert {item["status"] for item in changes} == {"applied"}


# ------------------------------------------------------- M5 replay of replacements
def event(eid, operation, value, category="preference", replacement_id=None, run_id="run-1"):
    ref = {"kind": "conversation_source", "source_id": f"src-{eid}"}
    if replacement_id:
        ref["replacement_id"] = replacement_id
    return {"id": eid, "run_id": run_id, "category": category, "operation": operation,
            "value": value, "scope": "durable", "status": "applied", "explicit_durable": True,
            "source_refs": [ref], "evidence": [], "reverts_id": None, "created_at": None}


def preferences(events, profile=EMPTY_PROFILE):
    return [item["value"] for item in replay_personal_changes(profile, events)["preferences"]]


def test_update_only_replaces_the_latest_preference_on_the_same_topic():
    events = [event("e1", "add", "подробное объяснение"),
              event("e2", "add", "сначала сам попробовать"),
              event("e3", "update", "короткие подсказки")]
    assert preferences(events) == ["сначала сам попробовать", "короткие подсказки"]
    events.append(event("e4", "update", "сначала ответ"))
    assert preferences(events) == ["короткие подсказки", "сначала ответ"]


def test_update_replaces_a_card_preference_on_the_same_topic():
    profile = {**EMPTY_PROFILE, "preferences": [
        {"name": "explanation_style", "value": "step_by_step"},
        {"name": "pace", "value": "slow"}]}
    assert preferences([event("e1", "update", "короткие подсказки")], profile) == [
        "slow", "короткие подсказки"]


def test_update_without_a_known_topic_only_adds():
    events = [event("e1", "add", "обращаться на ты"),
              event("e2", "update", "задачи на доске")]
    assert preferences(events) == ["обращаться на ты", "задачи на доске"]


def test_update_of_an_interest_never_drops_another_interest():
    events = [event("e1", "add", "футбол", category="interest"),
              event("e2", "update", "хоккей", category="interest")]
    values = replay_personal_changes(EMPTY_PROFILE, events)["interests"]
    assert [item["value"] for item in values] == ["футбол", "хоккей"]


@pytest.mark.parametrize("operation", ["add", "update"])
def test_pair_with_exact_removal_removes_only_that_value(operation):
    events = [event("e1", "add", "объяснять по шагам"),
              event("e2", "add", "подробное объяснение"),
              event("e3", "remove", "подробное объяснение", replacement_id="r1"),
              event("e4", operation, "короткие подсказки", replacement_id="r1")]
    assert preferences(events) == ["объяснять по шагам", "короткие подсказки"]


def test_pair_with_paraphrased_removal_falls_back_to_the_topic():
    events = [event("e1", "add", "очень подробно, по шагам"),
              event("e2", "remove", "длинные объяснения", replacement_id="r1"),
              event("e3", "add", "короткую подсказку", replacement_id="r1")]
    assert preferences(events) == ["короткую подсказку"]
