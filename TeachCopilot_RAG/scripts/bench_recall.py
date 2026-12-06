"""Benchmark only archive recall against a freshly created loopback database."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace
from uuid import uuid4, uuid5, NAMESPACE_URL

import psycopg2
from psycopg2 import sql
from psycopg2.extensions import make_dsn, parse_dsn
from psycopg2.extras import execute_values, Json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_app.store import Store
from local_app.unified_memory_recall import prewarm_conversation_session, recall_own_conversation
from scripts.load_memory import timing_summary

DAYS = 180
START = datetime(2025, 1, 1, 10, tzinfo=timezone.utc)
LEARNER = "bench-recall"
TOPICS = {
    "math.fractions": (
        "Как сравнить дроби с разными знаменателями и отметить их на числовой прямой?",
        "Приведи дроби к общему знаменателю, сравни числители и проверь порядок на прямой.",
    ),
    "math.geometry": (
        "Как найти площадь прямоугольника, если даны длина и ширина в сантиметрах?",
        "Перемножь длину и ширину. Не забудь записать результат в квадратных сантиметрах.",
    ),
    "russian.grammar": (
        "Как определить падеж существительного и проверить безударное окончание в предложении?",
        "Задай вопрос от главного слова к существительному и проверь гласную по образцу.",
    ),
    "science.plants": (
        "Почему листья разных растений меняют цвет осенью и когда они начинают опадать?",
        "С уменьшением светового дня растение расходует хлорофилл и проявляются другие пигменты.",
    ),
}
FACTS = {
    7: ("маяк Аврора", "Для макета маяка Аврора я выбрал медную фольгу."),
    34: ("экспедиция Барс", "Я назвал свою школьную экспедицию Барс."),
    61: ("гербарий Лазурь", "Я подписал гербарий Лазурь и положил его в зелёную папку."),
    88: ("фрегат Орион", "Во вчерашней задаче мой фрегат Орион нёс алое знамя."),
    126: ("тетрадь Кедр", "Моя тетрадь Кедр лежит в третьем ящике."),
    171: ("спектакль Жаворонок", "Я сыграл часовщика в спектакле Жаворонок."),
}
PROMPTS = (
    "Вспомни наш разговор про {cue}.",
    "Что я говорил про {cue}?",
    "Найди запись урока про {cue}.",
    "Какую подробность мы записали про {cue}?",
    "Напомни мой рассказ про {cue}.",
)


class HashRuntime:
    """Signed feature hashing with fixed-size L2-normalized word vectors."""

    settings = SimpleNamespace(embedding_model="bge-m3", ollama_url="http://127.0.0.1:11434")

    def embedding_model_identity(self):
        return "recall-bench-hash@" + hashlib.sha256(b"signed-word-hash-1024-v1").hexdigest()

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 1024
            for word, count in Counter(re.findall(r"[^\W\d_]+", text.casefold())).items():
                digest = hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest()
                index = int.from_bytes(digest[:2], "little") % len(vector)
                vector[index] += (1 if digest[2] & 1 else -1) * (1 + math.log(count))
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            else:
                vector[0] = 1.0
            vectors.append(vector)
        return vectors


def _dsns(dsn, database):
    params = parse_dsn(dsn)
    if params.get("host") not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The benchmark requires a loopback PostgreSQL host")
    if params.get("hostaddr") not in {None, "127.0.0.1", "::1"} or os.getenv("PGHOSTADDR"):
        raise ValueError("The benchmark requires a loopback PostgreSQL address")
    port = params.get("port", os.getenv("PGPORT", "5432"))
    if not port.isdecimal() or int(port) == 5434:
        raise ValueError("The benchmark requires a single PostgreSQL port other than 5434")
    if params.get("service") or os.getenv("PGSERVICE"):
        raise ValueError("The benchmark requires an explicit PostgreSQL connection")
    return (make_dsn(dsn, dbname="postgres", port=port, connect_timeout=5),
            make_dsn(dsn, dbname=database, port=port, connect_timeout=5))


def _seed(store):
    rng = random.Random(20261203)
    actor = store.create_account("learner@synthetic.test", "Synthetic", "unused", "student")["id"]
    teacher = store.create_account("teacher@synthetic.test", "Synthetic", "unused", "teacher")["id"]
    sessions, sources, pairs, corrections, facts = [], [], [], [], []
    for day in range(DAYS):
        started = START + timedelta(days=day)
        topic, (question, answer) = list(TOPICS.items())[day % len(TOPICS)]
        session = str(uuid5(NAMESPACE_URL, f"recall-bench-session-{day}"))
        sessions.append((session, LEARNER, actor, topic, started, started + timedelta(hours=1)))
        for turn in range(rng.randint(10, 20)):
            sent_at = started + timedelta(minutes=2 * turn)
            received_at = sent_at + timedelta(seconds=20)
            user_id, assistant_id = f"user-{day}-{turn}", f"assistant-{day}-{turn}"
            exercise = rng.randint(1, 200)
            user_text = f"Упражнение {exercise}. {question} Сегодня разбираю пример из учебника."
            if turn == 3 and day in FACTS:
                cue, user_text = FACTS[day]
                facts.append((cue, user_id))
            if turn == 6 and day in {21, 64, 101, 146}:
                corrections.append((f"correction-{day}", LEARNER, topic, teacher, "teacher",
                                    "Уточнение преподавателя: в условии указан следующий пример.",
                                    started + timedelta(days=1), True, user_id))
            assistant_text = f"{answer} Проверь рассуждение на примере номер {exercise + 1}."
            sources.extend([
                (user_id, LEARNER, topic, actor, "student", user_text, sent_at, False, None),
                (assistant_id, LEARNER, topic, actor, "assistant", assistant_text, received_at, False, None),
            ])
            pairs.append((session, LEARNER, f"turn-{turn}", user_id, assistant_id, "synthetic",
                          "completed", sent_at, received_at))
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO teachcopilot.learners(learner_id,pseudonym,grade,card)
                       VALUES (%s,'Synthetic',5,%s)""", (LEARNER, Json({"learner_id": LEARNER})))
        execute_values(cur, """INSERT INTO teachcopilot.learning_sessions
            (id,learner_id,actor_id,topic_id,created_at,completed_at,status) VALUES %s""",
            [(*session, "completed") for session in sessions])
        execute_values(cur, """INSERT INTO teachcopilot.memory_sources
            (id,learner_id,topic_id,actor_id,author_role,content,created_at,approved,
             corrects_source_id,learning_session_id) VALUES %s""",
            [(*row, sessions[int(row[0].split("-")[1])][0]) for row in sources]
            + [(*row, None) for row in corrections])
        execute_values(cur, """INSERT INTO teachcopilot.learning_messages
            (learning_session_id,learner_id,client_message_id,source_id,assistant_source_id,
             content_hash,status,created_at,completed_at) VALUES %s""", pairs)
    return actor, facts, len(sources), len(corrections), [session[0] for session in sessions]


def _contains_fact(store, actor, recall, expected):
    top_keys = [row["chunk_key"] for row in recall["diagnostics"].get("channels", [])[:5]]
    with store._connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT EXISTS (
            SELECT 1 FROM teachcopilot.unified_conversation_chunks
            WHERE learner_id=%s AND actor_id=%s AND chunk_key=ANY(%s) AND source_ids ? %s
        ) AS found""", (LEARNER, actor, top_keys, expected))
        return cur.fetchone()["found"]


def _run(store, runtime, *, prewarm=False):
    actor, facts, messages, corrections, sessions = _seed(store)
    prewarm_ms = None
    if prewarm:
        started = time.perf_counter()
        for session_id in sessions:
            outcome = prewarm_conversation_session(store, runtime, LEARNER, session_id)
            if outcome["status"] != "ready":
                raise RuntimeError(f"Prewarm did not index session {session_id}: {outcome}")
        prewarm_ms = round((time.perf_counter() - started) * 1000, 1)

    def measure(query):
        started = time.perf_counter()
        recall = recall_own_conversation(store, runtime, LEARNER, actor, query)
        elapsed = (time.perf_counter() - started) * 1000
        diagnostics = recall["diagnostics"]
        if diagnostics.get("degraded"):
            raise RuntimeError(f"Embedding channel degraded: {diagnostics['degraded_error']}")
        if diagnostics.get("span_rerank", {}).get("reason") == "rerank_degraded":
            raise RuntimeError(f"Message rerank degraded: {diagnostics['span_rerank']['rerank_error']}")
        return recall, elapsed

    _, first_call_ms = measure("С чего начали изучение дробей?")
    timings, quality, search_timings, rerank_timings = [], [], [], []
    for prompt in PROMPTS:
        for cue, expected in facts:
            recall, elapsed = measure(prompt.format(cue=cue))
            timings.append(elapsed)
            diagnostics = recall["diagnostics"]
            search_timings.append(diagnostics.get("search_latency_ms", 0))
            rerank_timings.append(diagnostics.get("span_rerank", {}).get("latency_ms", 0))
            quality.append(_contains_fact(store, actor, recall, expected))
    return {"mode": "prewarmed" if prewarm else "lazy", "prewarm_ms": prewarm_ms,
            "days": DAYS, "messages": messages, "corrections": corrections,
            "embedder": runtime.embedding_model_identity(),
            "first_call_ms": round(first_call_ms, 1),
            **{key: round(value, 1) for key, value in timing_summary(timings).items()},
            "search_p95_ms": round(timing_summary(search_timings)["p95_ms"], 1),
            "rerank_p95_ms": round(timing_summary(rerank_timings)["p95_ms"], 1),
            "recall_at_5": sum(quality) / len(quality), "hits_at_5": sum(quality),
            "fact_queries": len(quality)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=os.environ.get("TEACHCOPILOT_TEST_DSN"),
                        help="loopback PostgreSQL DSN with permission to create a disposable database")
    parser.add_argument("--ollama-url", help="use real local bge-m3 instead of deterministic word hashing")
    parser.add_argument("--prewarm", action="store_true", help="index all sessions before timing recall")
    args = parser.parse_args()
    if not args.dsn:
        parser.error("Provide --dsn or set TEACHCOPILOT_TEST_DSN")
    database = "teachcopilot_recall_bench_" + uuid4().hex[:12]
    try:
        admin_dsn, bench_dsn = _dsns(args.dsn, database)
    except ValueError as exc:
        parser.error(str(exc))
    runtime = HashRuntime()
    if args.ollama_url:
        from local_app.config import Settings
        from local_app.runtime import OllamaRuntime
        runtime = OllamaRuntime(Settings(database_url=bench_dsn, ollama_url=args.ollama_url))
    admin = psycopg2.connect(admin_dsn)
    try:
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
        try:
            store = Store(bench_dsn)
            store.migrate()
            print(json.dumps(_run(store, runtime, prewarm=args.prewarm), indent=2), flush=True)
        finally:
            with admin.cursor() as cur:
                cur.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database)))
    finally:
        admin.close()


if __name__ == "__main__":
    main()
