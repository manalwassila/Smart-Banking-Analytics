"""Transactional, rerunnable import of prepared UCI Taiwan data.

Creates only the isolated uci_taiwan schema. Existing conflicting rows abort
the transaction; identical rows are accepted as an idempotent rerun.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data/processed/uci_taiwan"
DDL = ROOT / "database/uci_taiwan_schema.sql"
ARTIFACT = ROOT / "models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib"


def _upsert_checked(conn, table: str, cols: list[str], rows: list[tuple], key: str):
    stage = f"stage_{table}"
    conn.execute(text(f'CREATE TEMP TABLE "{stage}" (LIKE uci_taiwan."{table}" INCLUDING DEFAULTS) ON COMMIT DROP'))
    placeholders = ",".join(f":v{i}" for i in range(len(cols)))
    names = ",".join(f'"{c}"' for c in cols)
    for start in range(0, len(rows), 1000):
        batch = rows[start:start+1000]
        conn.execute(text(f'INSERT INTO "{stage}" ({names}) VALUES ({placeholders})'),
                     [dict(zip((f"v{i}" for i in range(len(cols))), row)) for row in batch])
    compare = " AND ".join(f't."{c}" IS NOT DISTINCT FROM s."{c}"' for c in cols if c != key)
    mismatch = conn.execute(text(f'''SELECT count(*) FROM uci_taiwan."{table}" t JOIN "{stage}" s USING("{key}")
                                   WHERE NOT ({compare})''')).scalar_one()
    if mismatch:
        raise ValueError(f"{table}: {mismatch} existing keys conflict with source; transaction rolled back")
    conn.execute(text(f'''INSERT INTO uci_taiwan."{table}" ({names}) SELECT {names} FROM "{stage}"
                         ON CONFLICT ("{key}") DO NOTHING'''))


def import_data() -> dict:
    load_dotenv(ROOT / ".env")
    raw_url = os.getenv("DATABASE_URL")
    if not raw_url:
        raise RuntimeError("DATABASE_URL is not configured")
    url = make_url(raw_url)
    if url.database != "smart_banking_db":
        raise RuntimeError("Refusing import: DATABASE_URL does not target smart_banking_db")
    clients = pd.read_csv(PROCESSED / "uci_taiwan_clients.csv")
    months = pd.read_csv(PROCESSED / "uci_taiwan_monthly_history.csv")
    target = pd.read_csv(PROCESSED / "uci_taiwan_target.csv")
    features = pd.read_csv(PROCESSED / "uci_taiwan_features.csv")
    source_hash = json.loads((PROCESSED / "quality_report.json").read_text(encoding="utf-8"))["source_sha256"]
    artifact_hash = hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()
    manifest_path = ROOT / "models/uci_taiwan/advanced/rf_b_provenance_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    engine = create_engine(raw_url, pool_pre_ping=True, connect_args={"connect_timeout": 6})
    try:
        with engine.begin() as conn:
            if conn.execute(text("select current_database()" )).scalar_one() != "smart_banking_db":
                raise RuntimeError("Unexpected database identity")
            # Isolate prior application state. Never insert fake prediction/metric rows.
            base_tables_before = conn.execute(text("select count(*) from information_schema.tables where table_schema='public' and table_type='BASE TABLE'")).scalar_one()
            for statement in DDL.read_text(encoding="utf-8").split(";"):
                statement = statement.strip()
                if statement:
                    conn.exec_driver_sql(statement)
            cl_rows = list(clients[["ID","LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE"]].itertuples(index=False,name=None))
            mo_rows = list(months[["ID","month_index","period_label","payment_status","bill_amount","payment_amount"]].itertuples(index=False,name=None))
            ta_rows = list(target[["ID","TARGET"]].itertuples(index=False,name=None))
            def json_scalar(v):
                if pd.isna(v): return None
                return v.item() if hasattr(v, "item") else v
            fe_rows = [(int(r["ID"]), json.dumps({c: json_scalar(r[c]) for c in features.columns if c != "ID"}), 67, source_hash)
                       for _,r in features.iterrows()]
            _upsert_checked(conn,"clients",["id","limit_bal","sex","education","marriage","age"],cl_rows,"id")
            # Monthly PK is composite; stage and conflict checks are handled by dedicated path.
            conn.execute(text('CREATE TEMP TABLE stage_months (LIKE uci_taiwan.monthly_history INCLUDING DEFAULTS) ON COMMIT DROP'))
            conn.execute(text('INSERT INTO stage_months (id,month_index,period_label,payment_status,bill_amount,payment_amount) VALUES (:a,:b,:c,:d,:e,:f)'),
                         [dict(zip("abcdef",r)) for r in mo_rows])
            diff=conn.execute(text('''SELECT count(*) FROM uci_taiwan.monthly_history t JOIN stage_months s USING(id,month_index)
                 WHERE (t.period_label,t.payment_status,t.bill_amount,t.payment_amount) IS DISTINCT FROM (s.period_label,s.payment_status,s.bill_amount,s.payment_amount)''')).scalar_one()
            if diff: raise ValueError(f"monthly_history contains {diff} conflicting keys")
            conn.execute(text('''INSERT INTO uci_taiwan.monthly_history SELECT * FROM stage_months
                                 ON CONFLICT(id,month_index) DO NOTHING'''))
            _upsert_checked(conn,"outcomes",["id","default_next_month"],[(int(a),int(b)) for a,b in ta_rows],"id")
            _upsert_checked(conn,"features",["id","feature_values","feature_count","source_sha256"],fe_rows,"id")
            # Register artifact metadata only; metrics/predictions are not fabricated.
            conn.execute(text('''INSERT INTO uci_taiwan.model_registry(model_key,artifact_sha256,manifest)
              VALUES(:k,:h,CAST(:m AS jsonb)) ON CONFLICT(model_key) DO NOTHING'''),
              {"k":"uci-rf-b-experimental","h":artifact_hash,"m":json.dumps(manifest)})
            counts={t:conn.execute(text(f'SELECT count(*) FROM uci_taiwan."{t}"')).scalar_one()
                    for t in ["clients","monthly_history","outcomes","features","model_registry","predictions","metrics"]}
            expected={"clients":30000,"monthly_history":180000,"outcomes":30000,"features":30000}
            if any(counts[k]!=v for k,v in expected.items()): raise ValueError(f"Unexpected final counts: {counts}")
            base_tables_after=conn.execute(text("select count(*) from information_schema.tables where table_schema='public' and table_type='BASE TABLE'")).scalar_one()
            if base_tables_after!=base_tables_before: raise RuntimeError("Public synthetic table inventory changed")
            views=conn.execute(text("select table_name from information_schema.views where table_schema='uci_taiwan' order by table_name")).scalars().all()
            constraints=conn.execute(text("select count(*) from information_schema.table_constraints where constraint_schema='uci_taiwan'")).scalar_one()
            indexes=conn.execute(text("select count(*) from pg_indexes where schemaname='uci_taiwan'")).scalar_one()
        return {"counts":counts,"views":views,"constraints":constraints,"indexes":indexes,"public_table_count":base_tables_after}
    finally:
        engine.dispose()


if __name__ == "__main__":
    print(json.dumps(import_data(),indent=2))
