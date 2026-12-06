# Archive recall benchmark

The initial benchmark used disposable PostgreSQL databases and the deterministic 1024-dimensional hash embedder. The later BGE-M3 runs used the same workload. Neither mode calls a chat model. The same seed produced 5,364 Russian messages across 180 active days and four topics, with four approved corrections and six planted facts. The first call measured a cold index. The next 30 calls queried each fact in five ways. Recall@5 counts queries whose target source appears in one of the first five ranked chunks.

| Version | Cold first call | Warm p50 | Warm p95 | Recall@5 |
|---|---:|---:|---:|---:|
| Before (`179606c`) | 30,711.7 ms | 1,858.1 ms | 7,881.8 ms | 30/30 |
| Incremental index | 4,928.4 ms | 368.9 ms | 813.4 ms | 30/30 |
| Incremental index, fresh repeat | 5,247.2 ms | 400.3 ms | 826.7 ms | 30/30 |

The warm maxima were 8,994.7 ms before the fix and 2,134.2–2,289.7 ms after it. Both optimized hash-embedder runs met the 1,500 ms p95 target.

## Background prewarm

In lazy mode the first recall builds the chunk index. Later recalls embed any message-cache misses in the rerank pool. In prewarmed mode the benchmark uses the worker's prewarm function to index all 180 completed sessions and cache their whole-message vectors before measuring recall. The first call uses the same query in both modes. The warm percentiles cover the subsequent 30 fact queries.

| Mode (hash embedder) | Prewarm | First recall | Warm p50 | Warm p95 | Warm max | Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| Lazy | | 5,016.9 ms | 372.4 ms | 897.7 ms | 2,211.8 ms | 30/30 |
| Prewarmed | 31,698.7 ms | 506.6 ms | 339.7 ms | 737.1 ms | 861.0 ms | 30/30 |

The worker processes the completed session under its owner's recall scope, even when a teacher requested the job. It publishes the chunk index and both embedding caches together after verifying that the session inputs are unchanged. Embedding failures leave a `recall_prewarm` warning in the job result. Recall still fills misses on demand, including for sessions created before prewarming was available.

## BGE-M3 measurements

With local BGE-M3, the incremental index in lazy mode measured 3,770 ms p95 on the 30 queries. The prewarmed run recorded on 04.12.2026 took 83,652.9 ms to prewarm and 985.9 ms for the first recall. Its p50 was 992.2 ms, p95 was 1,061.9 ms and recall@5 was 30/30. The recorded p95 was 156.6 ms for SQL search and 328.0 ms for reranking.

## Reproduce the benchmark

```powershell
$env:PYTHONUTF8='1'
$env:TEACHCOPILOT_TEST_DSN='postgresql://USER:PASSWORD@127.0.0.1:55433/postgres'
uv run --locked python -B scripts/bench_recall.py
uv run --locked python -B scripts/bench_recall.py --prewarm
```

Set the DSN to a local PostgreSQL instance with pgvector and permission to create databases. Each invocation creates and drops its own loopback-only database and rejects port 5434. The JSON reports the mode, first recall latency, and warm `p50_ms`, `p95_ms`, and `max_ms`. The optional `--ollama-url` argument uses local BGE-M3 in either mode. To reproduce the BGE-M3 prewarmed mode, pass `--ollama-url http://127.0.0.1:11435 --prewarm`.

## Changes

- At baseline, `local_app/unified_memory_recall.py:338` and `:372` read, chunked, and indexed the entire eligible history on every request. `:432` passed all chunk keys back to PostgreSQL. `local_app/unified_memory_store.py:1118` issued an upsert for each resulting row and left superseded windows in storage. The full-text query at `:1218` allowed PostgreSQL to inline and repeat document-frequency work for common terms.
- [Migration 028](../db/migrations/028_recall_chunk_index.sql) records the chunk input fingerprint and count per learner, actor, recipe, and session. [The store](../local_app/unified_memory_store.py) updates changed sessions in a scoped transaction, deletes obsolete chunks with their stored vectors, and materializes each term's weight once. The normal rank query scopes the index in SQL. A partial-session view preserves exact date and current-turn exclusions.
- [Recall](../local_app/unified_memory_recall.py) still validates source and span membership against the authorized snapshot. It indexes approved correction text in place and delivers the original literal excerpt with its correction under the existing evidence budget. RRF uses k=60 and the existing cosine floor. After materialization, the measured SQL search p95 was 109.0 ms.

## Verification at the time of the index change

- `test_recall_reindexes_only_changed_sessions_and_removes_superseded_chunks` reproduced the repeated upsert before implementation. Baseline summary was `1 failed in 1.87s`.
- `test_recall_reuses_partial_session_without_ranking_excluded_turn` verifies repeated restricted requests skip writes and an interior day in an inclusive range remains searchable.
- Focused recall checks during implementation – `15 passed, 30 deselected in 12.83s`.
- PostgreSQL regressions after the fix – `2 passed in 3.32s`.
- Related PostgreSQL modules, including the existing recall tests – `2 failed, 271 passed in 102.69s (0:01:42)`. Both failures independently reproduced on `179606c` – `2 failed in 6.21s`. `test_timezones_capture_once_and_history_is_append_only` expects an unchanged timezone update to be rejected. `test_gold_keys_resolve_and_seven_day_view_holds` finds 1,770 rows under both history windows.
- Full non-live suite with the test DSN unset – `5 failed, 2789 passed, 349 skipped, 6 deselected, 3 warnings in 479.83s (0:07:59)`. The known failures were in `test_card_creator`, `test_card_updater` (three), and `test_task_designer`.

The authorized archive read, session fingerprints, and exact SQL scoring still scale with history size. Updating a very long session can rebuild that session's windows. The benchmark measures the six-month, daily-session workload, with separate cold-index timing.
