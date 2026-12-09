"""Validate the PostgreSQL BI contract without altering source data."""
from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text


REQUIRED_VIEWS = {
    "dim_client", "dim_model", "fact_credit_application",
    "fact_credit_prediction", "fact_model_metrics", "fact_repayment",
    "fact_credit_history", "fact_bureau_monthly", "fact_prediction_explanation",
    "v_portfolio_overview", "v_default_by_credit_type",
    "v_prediction_by_credit_type", "v_customer_financial_profile",
    "v_repayment_monthly",
}
SOURCE_KEYS = {
    "clients": "sk_id_curr",
    "financial_profiles": "sk_id_curr",
    "credit_applications": "sk_id_curr",
    "assets": "sk_id_curr",
    "insurance": "sk_id_curr",
    "decision_scenarios": "sk_id_curr",
    "credit_history": "sk_id_bureau",
    "repayments": "sk_id_instalment",
    "bureau_monthly": "sk_id_month",
}


def validate(database_url: str) -> dict:
    engine = create_engine(database_url, connect_args={"connect_timeout": 5})
    try:
        with engine.connect() as conn:
            views = set(conn.execute(text(
                "SELECT table_name FROM information_schema.views WHERE table_schema='bi'"
            )).scalars())
            missing = sorted(REQUIRED_VIEWS - views)
            if missing:
                raise AssertionError(f"Vues BI absentes: {missing}")

            source_counts = {}
            for table, key in SOURCE_KEYS.items():
                total, distinct_keys = conn.execute(text(
                    f"SELECT count(*), count(DISTINCT {key}) FROM public.{table}"
                )).one()
                if total != distinct_keys:
                    raise AssertionError(f"Clé primaire nulle ou dupliquée: {table}.{key}")
                source_counts[table] = total
            fk_count = conn.execute(text(
                "SELECT count(*) FROM pg_constraint c "
                "JOIN pg_namespace n ON n.oid=c.connamespace "
                "WHERE n.nspname='public' AND c.contype='f'"
            )).scalar_one()
            if fk_count < 8:
                raise AssertionError(f"Huit clés étrangères attendues, {fk_count} trouvées")

            counts = {
                "applications": conn.execute(text("SELECT count(*) FROM bi.fact_credit_application")).scalar_one(),
                "distinct_applications": conn.execute(text("SELECT count(DISTINCT sk_id_curr) FROM bi.fact_credit_application")).scalar_one(),
                "predictions": conn.execute(text("SELECT count(*) FROM bi.fact_credit_prediction")).scalar_one(),
                "distinct_prediction_ids": conn.execute(text("SELECT count(DISTINCT prediction_id) FROM bi.fact_credit_prediction")).scalar_one(),
                "explanations": conn.execute(text("SELECT count(*) FROM bi.fact_prediction_explanation")).scalar_one(),
                "repayments": conn.execute(text("SELECT sum(repayment_count) FROM bi.v_repayment_monthly")).scalar_one(),
            }
            partitions = dict(conn.execute(text(
                "SELECT context, count(*) FROM bi.fact_credit_prediction GROUP BY context"
            )).all())
            overview = conn.execute(text(
                "SELECT client_count, application_count, prediction_count, predicted_application_count "
                "FROM bi.v_portfolio_overview"
            )).one()._asdict()

            if counts["applications"] != counts["distinct_applications"]:
                raise AssertionError("La vue demande multiplie les lignes")
            if counts["predictions"] != counts["distinct_prediction_ids"]:
                raise AssertionError("La vue prédiction multiplie les lignes")
            if overview["application_count"] != counts["applications"]:
                raise AssertionError("KPI demande incohérent avec la vue de détail")
            if overview["prediction_count"] != counts["predictions"]:
                raise AssertionError("KPI prédiction incohérent avec le détail")

            return {"database": conn.execute(text("SELECT current_database()")).scalar_one(),
                    "source_row_counts": source_counts, "public_foreign_keys": fk_count,
                    "view_count": len(views), "row_counts": counts,
                    "prediction_partitions": partitions, "portfolio_kpis": overview,
                    "status": "passed"}
    finally:
        engine.dispose()


def main() -> None:
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL absent. Configurer localement .env; aucune URL/secrète n'est affichée.")
    print(json.dumps(validate(url), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
