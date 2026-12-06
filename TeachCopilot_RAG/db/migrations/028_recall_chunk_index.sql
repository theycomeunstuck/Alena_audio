-- One fingerprint per independently chunked session (or standalone source).
CREATE TABLE teachcopilot.unified_conversation_chunk_sessions (
    learner_id TEXT NOT NULL REFERENCES teachcopilot.learners(learner_id) ON DELETE CASCADE,
    actor_id TEXT NOT NULL,
    chunk_recipe TEXT NOT NULL,
    session_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    partial_fingerprint TEXT,
    partial_chunk_keys TEXT[] NOT NULL DEFAULT '{}',
    PRIMARY KEY (learner_id, actor_id, chunk_recipe, session_key)
);

ALTER TABLE teachcopilot.unified_conversation_chunks
    ADD COLUMN index_session_key TEXT,
    ADD COLUMN is_partial BOOLEAN NOT NULL DEFAULT FALSE;
CREATE INDEX unified_conversation_chunks_session_idx
    ON teachcopilot.unified_conversation_chunks(learner_id, actor_id, chunk_recipe, index_session_key);
