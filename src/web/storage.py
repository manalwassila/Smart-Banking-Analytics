"""Optional, append-only persistence for web analysis reports."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]


def _database_url() -> str | None:
    load_dotenv(ROOT / ".env")
    return os.getenv("DATABASE_URL")


def _engine():
    url = _database_url()
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 5}) if url else None


def persist_analysis(result: dict[str, Any], analysis_type: str) -> dict[str, Any]:
    """Persist one result when configured; return a safe status, never secrets."""
    if analysis_type not in {"analysis", "scenario"}:
        raise ValueError("Type d'analyse invalide.")
    engine = None
    try:
        engine = _engine()
        if engine is None:
            return {"stored": False, "status": "not_configured", "reason": "DATABASE_URL absent"}
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
        with engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO public.web_analysis_history
                    (analysis_id, client_id, analysis_type, result_json)
                VALUES (CAST(:analysis_id AS uuid), :client_id, :analysis_type, CAST(:result_json AS jsonb))
                ON CONFLICT (analysis_id) DO NOTHING
            """), {
                "analysis_id": result["analysis_id"],
                "client_id": result.get("client_id"),
                "analysis_type": analysis_type,
                "result_json": payload,
            })
        return {"stored": True, "status": "persisted"}
    except Exception as exc:
        return {"stored": False, "status": "unavailable", "reason": type(exc).__name__}
    finally:
        if engine is not None:
            engine.dispose()


def load_history(limit: int = 100) -> dict[str, Any]:
    """Read recent reports if configured; otherwise identify session-only mode."""
    if not 1 <= limit <= 500:
        raise ValueError("La limite d'historique doit être entre 1 et 500.")
    engine = None
    try:
        engine = _engine()
        if engine is None:
            return {"persistent": False, "status": "not_configured", "reports": []}
        with engine.connect() as connection:
            rows = connection.execute(text("""
                SELECT result_json FROM public.web_analysis_history
                ORDER BY created_at DESC LIMIT :limit
            """), {"limit": limit}).scalars().all()
        reports = [row if isinstance(row, dict) else json.loads(row) for row in rows]
        return {"persistent": True, "status": "available", "reports": reports}
    except Exception as exc:
        return {"persistent": False, "status": "unavailable", "reason": type(exc).__name__, "reports": []}
    finally:
        if engine is not None:
            engine.dispose()


def load_report(analysis_id: str) -> dict[str, Any] | None:
    """Fetch a previous report by UUID, returning None when unavailable/missing."""
    engine = None
    try:
        engine = _engine()
        if engine is None:
            return None
        with engine.connect() as connection:
            row = connection.execute(text("""
                SELECT result_json FROM public.web_analysis_history
                WHERE analysis_id = CAST(:analysis_id AS uuid)
            """), {"analysis_id": analysis_id}).scalar_one_or_none()
        if row is None:
            return None
        return row if isinstance(row, dict) else json.loads(row)
    except Exception:
        return None
    finally:
        if engine is not None:
            engine.dispose()
