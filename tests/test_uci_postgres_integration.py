"""Read-only integration assertions for the dedicated UCI PostgreSQL schema."""
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
URL = os.getenv("DATABASE_URL")


@pytest.fixture(scope="module")
def uci_db():
    if not URL:
        pytest.skip("DATABASE_URL not configured")
    engine = create_engine(URL, connect_args={"connect_timeout": 3})
    try:
        with engine.connect() as conn:
            conn.execute(text("select 1"))
        yield engine
    except Exception as exc:
        engine.dispose()
        pytest.skip(f"PostgreSQL integration endpoint unavailable: {type(exc).__name__}")
    engine.dispose()


def test_imported_volumes_and_only_real_oof_ml_rows(uci_db):
    with uci_db.connect() as c:
        counts = {t: c.execute(text(f"select count(*) from uci_taiwan.{t}")).scalar_one()
                  for t in ("clients", "monthly_history", "outcomes", "features", "predictions", "metrics")}
        # Three calibration methods each store three outer-fold rows plus
        # one nested OOF summary row: 3 * (3 + 1) = 12 metric records.
        assert counts == {"clients": 30000, "monthly_history": 180000, "outcomes": 30000,
                          "features": 30000, "predictions": 72000, "metrics": 12}


def test_foreign_keys_month_coverage_and_views(uci_db):
    with uci_db.connect() as c:
        assert c.execute(text("select count(*) from uci_taiwan.monthly_history h left join uci_taiwan.clients c using(id) where c.id is null")).scalar_one() == 0
        assert c.execute(text("select count(*) from uci_taiwan.clients c left join uci_taiwan.outcomes o using(id) where o.id is null")).scalar_one() == 0
        assert c.execute(text("select count(distinct month_index) from uci_taiwan.monthly_history")).scalar_one() == 6
        views = set(c.execute(text("select table_name from information_schema.views where table_schema='uci_taiwan'")).scalars())
        assert {"v_portfolio", "v_default_distribution", "v_credit_limit_profile", "v_monthly_payment_history",
                "v_payment_financials", "v_risk_profiles", "v_model_performance", "v_prediction_errors"} <= views
        portfolio = c.execute(text("select clients, defaults from uci_taiwan.v_portfolio")).one()
        assert tuple(portfolio) == (30000, 6636)


def test_synthetic_public_table_inventory_unchanged(uci_db):
    with uci_db.connect() as c:
        n = c.execute(text("select count(*) from information_schema.tables where table_schema='public' and table_type='BASE TABLE'")).scalar_one()
        assert n == 14
        assert c.execute(text("select count(*) from public.clients")).scalar_one() == 50000


def test_calibration_oof_registry_and_predictions_are_complete(uci_db):
    with uci_db.connect() as c:
        assert c.execute(text("select count(*) from uci_taiwan.model_registry where model_key like 'uci-rf-b-nested-oof-%'")).scalar_one() == 3
        assert c.execute(text("select count(*) from uci_taiwan.metrics where partition_name='nested_grouped_oof'")).scalar_one() == 3
        assert c.execute(text("select count(*) from uci_taiwan.predictions where context='oof_nested_grouped_v1'")).scalar_one() == 72000
        assert c.execute(text("select count(*) from uci_taiwan.v_model_performance where partition_name='nested_grouped_oof'")).scalar_one() == 3
        assert c.execute(text("select count(*) from uci_taiwan.v_prediction_errors where context='oof_nested_grouped_v1'")).scalar_one() > 0
        assert c.execute(text("select count(*) from (select id,model_key,context,count(*) from uci_taiwan.predictions where context='oof_nested_grouped_v1' group by id,model_key,context having count(*)>1) d")).scalar_one() == 0


def test_powerbi_postgres_sources_fully_materialize(uci_db):
    # Keep this list aligned with dashboard/scripts/build_uci_powerbi.py.
    sources = (
        "v_client_profile", "monthly_history", "v_oof_predictions",
        "v_model_metric_detail", "v_model_registry_bi", "v_shap_global",
        "v_shap_global_top20", "v_portfolio", "v_default_distribution",
        "v_credit_limit_profile", "v_monthly_payment_history",
        "v_payment_financials", "v_risk_profiles", "v_prediction_errors",
        "v_payment_status_distribution", "v_model_metric_comparison",
        "v_model_metric_folds", "v_data_quality_summary",
    )
    with uci_db.connect() as c:
        for source in sources:
            result = c.execution_options(stream_results=True).execute(text(f'SELECT * FROM uci_taiwan."{source}"'))
            count = 0
            while batch := result.fetchmany(4096):
                count += len(batch)
            result.close()
            assert count > 0, f"Power BI source {source} returned no rows"


def test_client_profile_integer_json_conversion_is_lossless(uci_db):
    with uci_db.connect() as c:
        # Decimal JSON spellings of integral counts remain valid; true fractions,
        # nulls, and non-numeric strings are not silently rounded or cast.
        rows = c.execute(text("""
            SELECT CASE
                     WHEN jsonb_typeof(j->'value')='number' THEN
                       CASE WHEN (j->>'value')::numeric=trunc((j->>'value')::numeric)
                            THEN ((j->>'value')::numeric)::integer
                            ELSE NULL::integer END
                     ELSE NULL::integer
                   END
            FROM (VALUES (jsonb_build_object('value', 2.0)),
                         (jsonb_build_object('value', 2.5)),
                         (jsonb_build_object('value', NULL::text)),
                         (jsonb_build_object('value', 'bad'))) AS x(j)
        """)).all()
        assert rows == [(2,), (None,), (None,), (None,)]
        assert c.execute(text("SELECT count(*) FROM uci_taiwan.v_client_profile WHERE positive_delay_month_count IS NULL")).scalar_one() == 0

    migration = (ROOT / "database" / "uci_taiwan_bi.sql").read_text(encoding="utf-8")
    assert "WHEN jsonb_typeof(f.feature_values->'positive_delay_month_count')='number' THEN" in migration
    assert "trunc((f.feature_values->>'positive_delay_month_count')::numeric)" in migration
    assert "ELSE NULL::integer" in migration
