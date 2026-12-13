-- Additive, append-only storage for application-generated analysis summaries.
-- Does not alter or remove any existing table or row.
CREATE TABLE IF NOT EXISTS public.web_analysis_history (
    analysis_id UUID PRIMARY KEY,
    client_id BIGINT NULL REFERENCES public.clients(sk_id_curr) ON DELETE SET NULL,
    analysis_type TEXT NOT NULL CHECK (analysis_type IN ('analysis', 'scenario')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    result_json JSONB NOT NULL,
    CONSTRAINT web_analysis_history_result_id_matches
        CHECK ((result_json ->> 'analysis_id')::UUID = analysis_id)
);

CREATE INDEX IF NOT EXISTS ix_web_analysis_history_created_at
    ON public.web_analysis_history (created_at DESC);
CREATE INDEX IF NOT EXISTS ix_web_analysis_history_client_created_at
    ON public.web_analysis_history (client_id, created_at DESC);
