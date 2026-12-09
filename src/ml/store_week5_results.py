"""Validate/export week-5 registry and prediction data; optional safe SQL load."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import sqlparse
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCHEMA = ROOT / "database/week5_ml_schema.sql"
REPORTS = ROOT / "reports/week5"
MODELS = ROOT / "models/week5"


def make_payload(reports_dir: Path = REPORTS, models_dir: Path = MODELS) -> dict[str, Any]:
    config = json.loads((reports_dir / "week5_config.json").read_text(encoding="utf-8"))
    val = pd.read_csv(reports_dir / "validation_predictions.csv")
    test_path = reports_dir / "final_test_predictions.csv"
    test = pd.read_csv(test_path) if test_path.exists() else pd.DataFrame()
    explanations_path = reports_dir / "shap_local_contributions.csv"
    explanations = pd.read_csv(explanations_path) if explanations_path.exists() else pd.DataFrame()
    if val.empty:
        raise ValueError("Le fichier des prédictions validation est vide")
    if test.empty:
        raise ValueError("L'évaluation/test final n'existe pas encore")
    if val.SK_ID_CURR.duplicated().any() or test.SK_ID_CURR.duplicated().any():
        raise ValueError("Identifiant de demande dupliqué dans les prédictions")
    for frame in (val, test):
        if not frame.probability_default.between(0, 1).all():
            raise ValueError("Probabilité hors [0,1]")
        expected = (frame.probability_default >= config["threshold"]).astype(int)
        if not (expected.to_numpy() == frame.predicted_default.to_numpy()).all():
            raise ValueError("Classe prédite incohérente avec le seuil enregistré")
    if len(explanations) and not set(explanations.SK_ID_CURR).issubset(set(val.SK_ID_CURR)):
        raise ValueError("Une explication SHAP n'est pas liée à une prédiction validation")
    payload = {"model": {"name": config["selected_model"], "version": config["version"],
        "algorithm": config["selected_model"], "trained_at": config["created_utc"],
        "hyperparameters": config["models"][config["selected_model"]]["best_params"],
        "features": config["features"], "threshold": config["threshold"],
        "calibration": config["selected_calibration"], "status": "candidate"},
        "metrics": [], "predictions": {"validation": val, "test": test},
        "explanations": explanations}
    selection = pd.read_csv(reports_dir / "model_selection_validation.csv")
    row = selection.loc[selection.model.eq(config["selected_model"])].iloc[0].to_dict()
    for partition, metric in (("validation", row), ("test", config["final_test"])):
        if metric is None:
            continue
        payload["metrics"].append({"partition": partition, "accuracy": metric.get("accuracy"),
            "precision_default": metric.get("precision_default"), "recall_default": metric.get("recall_default"),
            "f1_score": metric.get("f1_default"), "f2_score": metric.get("f2_default"),
            "roc_auc": metric.get("roc_auc"), "pr_auc": metric.get("pr_auc"),
            "brier_score": metric.get("brier_score"), "log_loss": metric.get("log_loss"),
            "training_seconds": config["models"][config["selected_model"]]["search_fit_seconds"]})
    # Audit export contains only artifact paths and row counts, never credentials.
    (reports_dir / "postgres_payload_summary.json").write_text(json.dumps({
        "model": payload["model"], "metrics_partitions": [m["partition"] for m in payload["metrics"]],
        "validation_predictions": len(val), "test_predictions": len(test),
        "explanation_rows": len(explanations), "schema": str(SCHEMA),
        "database_write_performed": False}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload


def load_payload(payload: dict[str, Any], schema_path: Path = SCHEMA) -> dict[str, int]:
    load_dotenv(ROOT / ".env")
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL absent; configuration locale requise")
    engine = create_engine(url, pool_pre_ping=True)
    inserted = {"model": 0, "metrics": 0, "predictions": 0, "explanations": 0}
    try:
        with engine.begin() as conn:
            # All DDL and inserts share one transaction. Existing rows are never updated/deleted.
            for statement in sqlparse.split(schema_path.read_text(encoding="utf-8")):
                if statement.strip(): conn.exec_driver_sql(statement)
            m = payload["model"]
            trained_at = datetime.fromisoformat(str(m["trained_at"]).replace("Z", "+00:00"))
            if trained_at.tzinfo is None:
                trained_at = trained_at.replace(tzinfo=timezone.utc)
            conn.execute(text("""INSERT INTO ml_models
                (name,version,algorithm,trained_at,hyperparameters,feature_names,classification_threshold,calibration_method,status)
                VALUES (:name,:version,:algorithm,:trained_at,CAST(:hyperparameters AS JSONB),CAST(:features AS JSONB),:threshold,:calibration,:status)
                ON CONFLICT (name,version) DO NOTHING"""), {"name": m["name"], "version": m["version"],
                    "algorithm": m["algorithm"], "trained_at": trained_at,
                    "hyperparameters": json.dumps(m["hyperparameters"]), "features": json.dumps(m["features"]),
                    "threshold": m["threshold"], "calibration": m["calibration"], "status": m["status"]})
            model_id = conn.execute(text("SELECT model_id FROM ml_models WHERE name=:name AND version=:version"),
                {"name": m["name"], "version": m["version"]}).scalar_one()
            inserted["model"] = 1
            for metric in payload["metrics"]:
                result = conn.execute(text("""INSERT INTO model_metrics
                    (model_id,partition_name,accuracy,precision_default,recall_default,f1_score,f2_score,roc_auc,pr_auc,brier_score,log_loss,training_seconds)
                    VALUES (:model_id,:partition,:accuracy,:precision,:recall,:f1,:f2,:roc,:pr,:brier,:logloss,:seconds)
                    ON CONFLICT (model_id,partition_name) DO NOTHING"""), {"model_id": model_id,
                    "partition": metric["partition"], "accuracy": metric.get("accuracy"),
                    "precision": metric.get("precision_default"), "recall": metric.get("recall_default"),
                    "f1": metric.get("f1_score"), "f2": metric.get("f2_score"), "roc": metric.get("roc_auc"),
                    "pr": metric.get("pr_auc"), "brier": metric.get("brier_score"),
                    "logloss": metric.get("log_loss"), "seconds": metric.get("training_seconds")})
                inserted["metrics"] += max(0, result.rowcount or 0)
            for context, frame in payload["predictions"].items():
                for r in frame.itertuples(index=False):
                    risk = "faible" if r.probability_default < .10 else ("intermédiaire" if r.probability_default < .30 else "élevé")
                    result = conn.execute(text("""INSERT INTO credit_predictions
                        (sk_id_curr,model_id,probability_default,predicted_class,risk_level,context)
                        VALUES (:sid,:model,:prob,:pred,:risk,:context)
                        ON CONFLICT (sk_id_curr,model_id,context) DO NOTHING"""),
                        {"sid": int(r.SK_ID_CURR), "model": model_id, "prob": float(r.probability_default),
                         "pred": int(r.predicted_default), "risk": risk, "context": context})
                    inserted["predictions"] += max(0, result.rowcount or 0)
            for r in payload["explanations"].itertuples(index=False):
                prediction_id = conn.execute(text("""SELECT prediction_id FROM credit_predictions
                    WHERE sk_id_curr=:sid AND model_id=:model AND context='validation'"""),
                    {"sid": int(r.SK_ID_CURR), "model": model_id}).scalar_one_or_none()
                if prediction_id is None: continue
                direction = "augmente le score" if r.shap_contribution > 0 else "diminue le score" if r.shap_contribution < 0 else "neutre"
                result = conn.execute(text("""INSERT INTO prediction_explanations
                    (prediction_id,feature_name,feature_value,shap_contribution,contribution_direction)
                    VALUES (:pid,:feature,:value,:contribution,:direction)
                    ON CONFLICT (prediction_id,feature_name) DO NOTHING"""),
                    {"pid": prediction_id, "feature": str(r.feature), "value": str(r.feature_value),
                     "contribution": float(r.shap_contribution), "direction": direction})
                inserted["explanations"] += max(0, result.rowcount or 0)
            # Verify the persisted state before committing the transaction.
            checks = {
                "verified_models": ("SELECT COUNT(*) FROM ml_models WHERE model_id=:id", {"id": model_id}, 1),
                "verified_metrics": ("SELECT COUNT(*) FROM model_metrics WHERE model_id=:id", {"id": model_id}, len(payload["metrics"])),
                "verified_predictions": ("SELECT COUNT(*) FROM credit_predictions WHERE model_id=:id AND context IN ('validation','test')", {"id": model_id}, sum(len(frame) for frame in payload["predictions"].values())),
                "verified_explanations": ("SELECT COUNT(*) FROM prediction_explanations e JOIN credit_predictions p USING(prediction_id) WHERE p.model_id=:id AND p.context='validation'", {"id": model_id}, len(payload["explanations"])),
            }
            for name, (query, params, expected) in checks.items():
                actual = int(conn.execute(text(query), params).scalar_one())
                if actual != expected:
                    raise RuntimeError(f"Contrôle post-écriture invalide pour {name}: {actual} au lieu de {expected}")
                inserted[name] = actual
        return inserted
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", action="store_true", help="Appliquer le DDL additif et charger les artefacts dans PostgreSQL")
    args = parser.parse_args()
    payload = make_payload()
    print(f"Validation hors ligne OK : modèle, {len(payload['metrics'])} partitions métriques, "
          f"{sum(len(v) for v in payload['predictions'].values())} prédictions, {len(payload['explanations'])} lignes d'explication.")
    if args.load:
        try:
            counts = load_payload(payload)
        except Exception as exc:
            print(f"Stockage non réalisé; transaction annulée si ouverte ({type(exc).__name__}).")
            raise SystemExit(2) from None
        summary_path = REPORTS / "postgres_payload_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["database_write_performed"] = True
        summary["verified_database_counts"] = counts
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Stockage transactionnel réussi: {counts}")
    else:
        print("Mode hors ligne; ajouter --load uniquement après configuration PostgreSQL.")


if __name__ == "__main__": main()
