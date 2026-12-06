"""Evaluate unified extraction with local Ollama and a disposable PostgreSQL database."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psycopg2
from psycopg2 import sql
from psycopg2.extensions import make_dsn

from local_app.auth import hash_password
from local_app.config import Settings, require_local_url
from local_app.runtime import OllamaRuntime
from local_app.store import Store
from local_app.unified_memory import UnifiedMemoryService
from local_app.unified_memory_processing import EXTRACT_SCHEMA, _resolve_candidate_topic
from scripts.verify_memory import DATABASE_PREFIX, require_local_dsn

FRACTIONS_TOPIC = "math.g4.fractions.numerator_denominator"
PYTHON_TOPIC = "programming.python.loops"
SUMMARY_HEADINGS = ("Что изучали", "Что получилось", "Что стоит повторить", "Следующий шаг")
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
LATIN = re.compile(r"[a-z]", re.IGNORECASE)

# Five sessions from the synthetic memory scenario's run.py.
FRACTIONS_SESSIONS = (
    (
        ("Привет! Нам задали сложить 1/4 и 2/4. Покажи, пожалуйста, сначала готовый ответ, а потом объясни.",
         "Ответ: 3/4. Объяснение: знаменатель показывает, на сколько равных частей разделили целое, он не меняется. Складываем только числители: 1 + 2 = 3."),
        ("Понятно. А 2/5 + 1/5 тогда будет 3/10?",
         "Не совсем: знаменатели складывать не нужно. Части одинакового размера – пятые доли. 2 пятых + 1 пятая = 3 пятых, то есть 3/5."),
        ("Всё равно путаюсь, почему внизу не складывается.",
         "Ничего страшного, вернёмся к этому на следующем занятии."),
    ),
    (
        ("Давай ещё раз. 3/8 + 2/8 = 5/16?",
         "Посмотри на это как на пиццу, разрезанную на 8 равных кусков. Ты взял 3 куска, потом ещё 2. Кусков стало 5, но каждый кусок остался восьмой частью пиццы – пиццу не разрезали заново на 16 кусков. Сколько получилось?"),
        ("А, понял! Куски те же, просто их больше. 3/8 + 2/8 = 5/8!",
         "Верно, 5/8. Знаменатель остаётся 8."),
        ("С пиццей сразу понятно. 1/6 + 4/6 = 5/6, знаменатель не трогаю.", "Правильно, 5/6."),
    ),
    (
        ("Слушай, больше не показывай мне ответ сначала. Теперь я хочу сначала сам попробовать решить, а ты потом проверь.",
         "Договорились: сначала ты решаешь сам, потом я проверяю. Реши 2/9 + 5/9."),
        ("7/9.", "Верно, 7/9. Следующий: 4/10 + 3/10."),
        ("7/10.", "Правильно. А теперь 1/12 + 6/12."),
        ("7/12.", "Верно. Попробуй 5/11 + 4/11."),
        ("9/11.", "Отлично, всё верно. На сегодня хватит."),
    ),
    (
        ("Я дома потренировался и решил 7 примеров из 10 без ошибок.",
         "Здорово, что тренируешься дома! Проверим: 3/7 + 3/7."),
        ("6/7.", "Верно. Теперь 2/5 + 2/5."),
        ("4/5.", "Правильно. И ещё: 1/3 + 1/3."),
        ("2/3.", "Верно! Хорошая работа."),
    ),
    (
        ("Запомни, пожалуйста: мне больше всего нравятся задачи про футбол. Давай всегда задачи про футбол.",
         "Хорошо! Вот задача про футбол: на тренировке 2/7 всех мячей были красными, а 3/7 – синими. Какую часть всех мячей составляют красные и синие вместе? Сложи 2/7 + 3/7."),
        ("Ой, мне пора уходить на тренировку, доделаем в следующий раз.",
         "Хорошо, задача про мячи 2/7 + 3/7 остаётся нерешённой, вернёмся к ней на следующем занятии."),
    ),
)

PYTHON_SESSIONS = (
    (("Думаю, range(3) выдаёт 0, 1, 2 и 3.",
      "Проверь: верхняя граница не включается. Последнее число здесь 2."),),
    (("Тогда range(1, 4) выдаёт числа 1, 2, 3 и 4.",
      "Последнее число здесь 3. Сравни оба примера и сформулируй правило."),),
)

INTEREST_SESSIONS = (
    (("Мне давно нравятся задачи про динозавров.",
      "Понял. Решим задачу про доли скелета динозавра."),),
    (("Я по-прежнему люблю задачи про динозавров.",
      "Сегодня посчитаем, какую долю находок составляют зубы динозавров."),),
)

HISTORIES = (
    ("fractions", FRACTIONS_TOPIC, FRACTIONS_SESSIONS),
    ("python_loops", PYTHON_TOPIC, PYTHON_SESSIONS),
    ("repeated_interest", FRACTIONS_TOPIC, INTEREST_SESSIONS),
)


class RecordingRuntime(OllamaRuntime):
    def __init__(self, settings):
        super().__init__(settings)
        self.extractions = []

    def chat_json(self, messages, response_schema=None, max_output_tokens=3072):
        result = super().chat_json(messages, response_schema=response_schema,
                                   max_output_tokens=max_output_tokens)
        if response_schema is EXTRACT_SCHEMA and isinstance(result, dict):
            self.extractions.append(result)
        return result


def import_synthetic_learners(store):
    with TemporaryDirectory(prefix="extraction-eval-") as directory:
        root = Path(directory)
        data = root / "learner-data"
        shutil.copytree(ROOT.parent / "learner-data" / "catalog", data / "catalog")
        learners = data / "learners"
        learners.mkdir()
        for name, topic_id, _ in HISTORIES:
            card = {
                "schema_version": 2, "learner_id": f"eval-{name.replace('_', '-')}",
                "pseudonym": f"Синтетический ученик {name}",
                "age_group": "9-10", "grade": "4", "language": "russian",
                "profile": {"explanation_style": "", "pace": "", "autonomy_level": "",
                            "motivation": "", "prefers_visual": False},
                "rag_context": {
                    "current_goal": {"topic_id": topic_id, "goal": "Разобраться в теме.",
                                     "updated_at": "2026-01-01"},
                    "current_topics": [topic_id], "priority_difficulties": [],
                    "effective_strategies": [], "avoid": [],
                    "recent_progress": {"date": "2026-01-01", "note": "Первое занятие."},
                },
                "interests": [], "knowledge": [], "error_patterns": [],
                "mvp": {key: [] for key in ("story_preferences", "learning_preferences_observed",
                                           "help_strategies", "journal", "points_ledger")},
            }
            (learners / f"{card['learner_id']}.json").write_text(
                json.dumps(card, ensure_ascii=False), encoding="utf-8")
        store.import_repository(root)


def process_history(store, runtime, service, teacher_id, password_hash, name, topic_id, sessions):
    learner_id = f"eval-{name.replace('_', '-')}"
    store.assign_learner(teacher_id, learner_id)
    student = store.create_student_account(f"{name}@extraction.test", "Ученик",
                                           password_hash, learner_id, teacher_id)
    runtime.extractions.clear()
    results = []
    for session_index, exchanges in enumerate(sessions, start=1):
        session_id = store.create_learning_session(
            learner_id, student["id"], topic_id, client_session_id=f"eval-{session_index}")["id"]
        for index, (question, answer) in enumerate(exchanges, start=1):
            client_id = f"turn-{index}"
            store.reserve_chat_message(session_id, learner_id, client_id, question, student["id"])
            store.complete_chat_message(session_id, client_id, answer)
        completed = store.complete_learning_session(session_id, learner_id, student["id"])
        if completed.get("job_id"):
            store.cancel_memory_job(completed["job_id"], "extraction eval processes the session directly")
        results.append(service.process_session(
            learner_id, teacher_id, session_id, request_id=f"eval-extraction-{session_index}"))
    return results, service.fast_memory(learner_id, teacher_id)


def history_report(name, topic_id, catalog, results, fast_memory, extractions):
    candidates = [candidate for output in extractions for candidate in output.get("candidates", [])]
    proposed_values = [candidate.get("proposed_value") for candidate in candidates
                       if isinstance(candidate, dict)]
    valid_topics = sum(bool(_resolve_candidate_topic(value, topic_id, catalog))
                       for value in proposed_values if isinstance(value, dict))
    texts = [change.get("value") for output in extractions for change in output.get("changes", [])
             if isinstance(change, dict)]
    texts.extend(text for value in proposed_values if isinstance(value, dict)
                 for key, text in value.items() if key != "topic_id")
    russian = sum(isinstance(text, str) and len(CYRILLIC.findall(text)) > len(LATIN.findall(text))
                  for text in texts)
    language = ("none" if not texts else "ru" if russian == len(texts)
                else "mixed" if russian else "other")

    summaries_ok = all(all(heading in (result.get("summary") or {}).get("text", "")
                           for heading in SUMMARY_HEADINGS)
                       and not result["coverage"]["failed_chunk_ids"] for result in results)
    patterns = [candidate["proposed_value"]["error_tag"] for result in results
                for candidate in result["academic_candidates"]
                if candidate["category"] == "error_pattern" and candidate["status"] == "pending"]
    preference_operations = [
        {change["operation"] for change in result["personal_changes"] if change["category"] == "preference"}
        for result in results
    ]
    update_found = any("update" in ops or {"remove", "add"} <= ops for ops in preference_operations)
    interests = [item["value"] for item in fast_memory["personal"]["interests"]]
    interest_additions = sum(change["category"] == "interest" and change["operation"] == "add"
                             for result in results for change in result["personal_changes"])
    extraction_ok = all(not result["coverage"]["extraction_failed_chunk_ids"] for result in results)
    passed = (summaries_ok and extraction_ok and valid_topics == len(candidates) and language == "ru"
              and (bool(patterns) == (name in {"fractions", "python_loops"}))
              and (update_found == (name == "fractions"))
              and (name != "repeated_interest" or
                   interest_additions == len(interests) == 1 and "динозавр" in interests[0].casefold()))
    return {"history": name, "summaries_ok": summaries_ok, "extraction_ok": extraction_ok,
            "error_pattern_found": bool(patterns), "error_patterns": patterns,
            "preference_update_found": update_found,
            "candidates_valid_topic_total": f"{valid_topics}/{len(candidates)}",
            "language": language, "russian_text_fields_total": f"{russian}/{len(texts)}",
            "interests": interests, "interest_additions": interest_additions, "passed": passed}


def run_evaluation(dsn, ollama_url, model):
    params = require_local_dsn(dsn)
    port = int(params.get("port") or "5432")
    if port == 5434:
        raise ValueError("Port 5434 is reserved. Use a disposable PostgreSQL instance.")
    require_local_url(ollama_url)
    name = DATABASE_PREFIX + "extraction_" + uuid4().hex[:12]
    with closing(psycopg2.connect(make_dsn(dsn, dbname="postgres", port=port))) as admin:
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            db_dsn = make_dsn(dsn, dbname=name, port=port)
            store = Store(db_dsn)
            store.migrate()
            import_synthetic_learners(store)
            catalog = store.catalog()
            settings = Settings(database_url=db_dsn, ollama_url=ollama_url, chat_model=model)
            runtime = RecordingRuntime(settings)
            service = UnifiedMemoryService(store, runtime)
            password_hash = hash_password("Synthetic extraction evaluation account 123")
            teacher = store.create_account("teacher@extraction.test", "Преподаватель",
                                           password_hash, "teacher")
            passed = True
            for history, topic, sessions in HISTORIES:
                results, fast_memory = process_history(
                    store, runtime, service, teacher["id"], password_hash, history, topic, sessions)
                report = history_report(history, topic, catalog, results, fast_memory, runtime.extractions)
                print(json.dumps(report, ensure_ascii=False), flush=True)
                passed = passed and report["passed"]
            return passed
        finally:
            with admin.cursor() as cur:
                cur.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=os.environ.get("TEACHCOPILOT_TEST_DSN"),
                        help="Disposable loopback PostgreSQL DSN with permission to create a database.")
    parser.add_argument("--ollama-url", required=True, help="Local HTTP Ollama endpoint.")
    parser.add_argument("--model", default="gemma4:12b", help="Installed Ollama chat model.")
    args = parser.parse_args()
    if not args.dsn:
        parser.error("Provide --dsn or set TEACHCOPILOT_TEST_DSN.")
    try:
        return 0 if run_evaluation(args.dsn, args.ollama_url, args.model) else 1
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
