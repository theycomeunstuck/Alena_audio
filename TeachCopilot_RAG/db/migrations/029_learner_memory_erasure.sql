-- A recreated learner ID must never reuse a previous memory epoch.
CREATE SEQUENCE teachcopilot.memory_erase_epoch_seq AS BIGINT;
ALTER TABLE teachcopilot.learners ADD COLUMN memory_erase_epoch BIGINT NOT NULL
    DEFAULT nextval('teachcopilot.memory_erase_epoch_seq');

-- Opaque cleanup keys survive a full erase. No transcript or model response is stored here.
CREATE TABLE teachcopilot.memory_erase_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    learner_id TEXT NOT NULL,
    requested_by UUID NOT NULL,
    full_erase BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    memory_job_ids TEXT[] NOT NULL,
    graph_group_ids TEXT[] NOT NULL,
    memory_journal_path TEXT NOT NULL,
    chat_journal_path TEXT NOT NULL,
    memory_status TEXT NOT NULL DEFAULT 'pending',
    chat_status TEXT NOT NULL DEFAULT 'pending',
    graph_status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX memory_erase_requests_learner_idx
    ON teachcopilot.memory_erase_requests (learner_id, created_at);
