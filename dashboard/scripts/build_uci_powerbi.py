"""Build an isolated UCI Taiwan PBIP report from the live PostgreSQL schema."""
from __future__ import annotations

import json
import os
import re
import uuid
import argparse
import shutil
from pathlib import Path

from dotenv import load_dotenv
import psycopg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dashboard" / "Smart_Banking_Analytics_UCI_Project"
REPORT = OUT / "Smart_Banking_Analytics_UCI.Report"
MODEL = OUT / "Smart_Banking_Analytics_UCI.SemanticModel"
THEME_NAME = "Smart_Banking_Analytics_UCI_Theme.json"
PAGES = REPORT / "definition" / "pages"
TABLES = MODEL / "definition" / "tables"
SCHEMA = "uci_taiwan"
DB = "smart_banking_db"

# Base tables and pre-aggregated views have distinct, documented grains. The
# client dimension is one row/client; monthly history and OOF are separate facts.
SOURCES = {
    "Client Profile": "v_client_profile",
    "Monthly History": "monthly_history",
    "OOF Predictions": "v_oof_predictions",
    "Model Metrics": "v_model_metric_detail",
    "Model Registry": "v_model_registry_bi",
    "SHAP Global": "v_shap_global",
    "SHAP Top 20": "v_shap_global_top20",
    "Portfolio Summary": "v_portfolio",
    "Default Distribution": "v_default_distribution",
    "Credit Limit Profile": "v_credit_limit_profile",
    "Monthly History Summary": "v_monthly_payment_history",
    "Financial Period Summary": "v_payment_financials",
    "Risk Profiles": "v_risk_profiles",
    "Prediction Errors": "v_prediction_errors",
    "Payment Status Distribution": "v_payment_status_distribution",
    "Model Comparison Summary": "v_model_metric_comparison",
    "Model Fold Metrics": "v_model_metric_folds",
    "Data Quality Summary": "v_data_quality_summary",
}

MEASURES = [
    ("Nombre de clients", "DISTINCTCOUNT('Client Profile'[Identifiant client])", "#,##0"),
    ("Défauts observés", "CALCULATE([Nombre de clients], 'Client Profile'[Cible observée] = 1)", "#,##0"),
    ("Clients sans défaut observé", "CALCULATE([Nombre de clients], 'Client Profile'[Cible observée] = 0)", "#,##0"),
    ("Taux de défaut observé", "DIVIDE([Défauts observés], [Nombre de clients])", "0.00%"),
    ("Limite moyenne (TWD)", "AVERAGE('Client Profile'[Limite de crédit (TWD)])", "#,##0 \"TWD\""),
    ("Limite totale (TWD)", "SUM('Client Profile'[Limite de crédit (TWD)])", "#,##0 \"TWD\""),
    ("Montant facturé total (TWD)", "SUM('Monthly History'[Montant facturé (TWD)])", "#,##0 \"TWD\""),
    ("Montant remboursé total (TWD)", "SUM('Monthly History'[Montant remboursé (TWD)])", "#,##0 \"TWD\""),
    ("Ratio remboursé / facturé", "DIVIDE([Montant remboursé total (TWD)], [Montant facturé total (TWD)])", "0.00%"),
    ("Mois client en retard", "CALCULATE(SUM('Payment Status Distribution'[Mois clients]), 'Payment Status Distribution'[Code statut paiement] > 0)", "#,##0"),
    ("Part des mois en retard", "DIVIDE([Mois client en retard], SUM('Payment Status Distribution'[Mois clients]))", "0.00%"),
    ("Effectif du segment de risque", "SUM('Risk Profiles'[Effectif clients])", "#,##0"),
    ("Taux de défaut pondéré par segment", "DIVIDE(SUMX('Risk Profiles', 'Risk Profiles'[Taux de défaut observé] * 'Risk Profiles'[Effectif clients]), SUM('Risk Profiles'[Effectif clients]))", "0.00%"),
    ("Effectif de la tranche de crédit", "SUM('Credit Limit Profile'[Effectif clients])", "#,##0"),
    ("Taux de défaut de la tranche de crédit", "DIVIDE([Défauts observés], [Nombre de clients])", "0.00%"),
    ("Cas OOF RF-B brut", "CALCULATE(COUNTROWS('OOF Predictions'), 'OOF Predictions'[Identifiant modèle] = \"uci-rf-b-nested-oof-raw\")", "#,##0"),
    ("Vrais positifs OOF", "CALCULATE([Cas OOF RF-B brut], 'OOF Predictions'[Résultat de classification] = \"Vrai positif\")", "#,##0"),
    ("Vrais négatifs OOF", "CALCULATE([Cas OOF RF-B brut], 'OOF Predictions'[Résultat de classification] = \"Vrai négatif\")", "#,##0"),
    ("Faux positifs OOF", "CALCULATE([Cas OOF RF-B brut], 'OOF Predictions'[Résultat de classification] = \"Faux positif\")", "#,##0"),
    ("Faux négatifs OOF", "CALCULATE([Cas OOF RF-B brut], 'OOF Predictions'[Résultat de classification] = \"Faux négatif\")", "#,##0"),
    ("Accuracy OOF RF-B brut", "DIVIDE([Vrais positifs OOF] + [Vrais négatifs OOF], [Cas OOF RF-B brut])", "0.00%"),
    ("Précision OOF RF-B brut", "DIVIDE([Vrais positifs OOF], [Vrais positifs OOF] + [Faux positifs OOF])", "0.00%"),
    ("Recall OOF RF-B brut", "DIVIDE([Vrais positifs OOF], [Vrais positifs OOF] + [Faux négatifs OOF])", "0.00%"),
    ("F1 OOF RF-B brut", "DIVIDE(2 * [Précision OOF RF-B brut] * [Recall OOF RF-B brut], [Précision OOF RF-B brut] + [Recall OOF RF-B brut])", "0.00%"),
    ("F2 OOF RF-B brut", "DIVIDE(5 * [Précision OOF RF-B brut] * [Recall OOF RF-B brut], 4 * [Précision OOF RF-B brut] + [Recall OOF RF-B brut])", "0.00%"),
    ("Taux de faux positifs OOF", "DIVIDE([Faux positifs OOF], [Vrais négatifs OOF] + [Faux positifs OOF])", "0.00%"),
    ("Spécificité OOF RF-B brut", "DIVIDE([Vrais négatifs OOF], [Vrais négatifs OOF] + [Faux positifs OOF])", "0.00%"),
    ("Probabilité OOF moyenne", "CALCULATE(AVERAGE('OOF Predictions'[Probabilité de défaut]), 'OOF Predictions'[Identifiant modèle] = \"uci-rf-b-nested-oof-raw\")", "0.00%"),
    ("ROC-AUC moyen par pli", "CALCULATE(AVERAGE('Model Fold Metrics'[ROC-AUC]), 'Model Fold Metrics'[Méthode de calibration] = \"Sans calibration\")", "0.0000"),
    ("Précision moyenne par pli", "CALCULATE(AVERAGE('Model Fold Metrics'[Average Precision]), 'Model Fold Metrics'[Méthode de calibration] = \"Sans calibration\")", "0.0000"),
    ("Brier moyen par pli", "CALCULATE(AVERAGE('Model Fold Metrics'[Brier]), 'Model Fold Metrics'[Méthode de calibration] = \"Sans calibration\")", "0.0000"),
    ("Log Loss moyen par pli", "CALCULATE(AVERAGE('Model Fold Metrics'[Log Loss]), 'Model Fold Metrics'[Méthode de calibration] = \"Sans calibration\")", "0.0000"),
    ("Seuil moyen par pli", "CALCULATE(AVERAGE('Model Fold Metrics'[Seuil retenu]), 'Model Fold Metrics'[Méthode de calibration] = \"Sans calibration\")", "0.00000"),
    ("ROC-AUC OOF global RF-B brut", "CALCULATE(MAX('Model Comparison Summary'[ROC-AUC]), REMOVEFILTERS('Model Comparison Summary'), 'Model Comparison Summary'[Identifiant modèle] = \"uci-rf-b-nested-oof-raw\", 'Model Comparison Summary'[Partition d’évaluation] = \"nested_grouped_oof\")", "0.00000"),
    ("Average Precision OOF global RF-B brut", "CALCULATE(MAX('Model Comparison Summary'[Average Precision]), REMOVEFILTERS('Model Comparison Summary'), 'Model Comparison Summary'[Identifiant modèle] = \"uci-rf-b-nested-oof-raw\", 'Model Comparison Summary'[Partition d’évaluation] = \"nested_grouped_oof\")", "0.00000"),
    ("Brier OOF global RF-B brut", "CALCULATE(MAX('Model Comparison Summary'[Brier]), REMOVEFILTERS('Model Comparison Summary'), 'Model Comparison Summary'[Identifiant modèle] = \"uci-rf-b-nested-oof-raw\", 'Model Comparison Summary'[Partition d’évaluation] = \"nested_grouped_oof\")", "0.00000"),
    ("Log Loss OOF global RF-B brut", "CALCULATE(MAX('Model Comparison Summary'[Log Loss]), REMOVEFILTERS('Model Comparison Summary'), 'Model Comparison Summary'[Identifiant modèle] = \"uci-rf-b-nested-oof-raw\", 'Model Comparison Summary'[Partition d’évaluation] = \"nested_grouped_oof\")", "0.00000"),
    ("Cellules source manquantes", "MAX('Data Quality Summary'[Cellules sources manquantes])", "#,##0"),
    ("Profils identiques conservés", "MAX('Data Quality Summary'[Profils identiques répétés])", "#,##0"),
    ("Variables du modèle", "MAX('Data Quality Summary'[Maximum de variables])", "#,##0"),
]

COLUMN_LABELS = {
    "id": "Identifiant client", "limit_bal": "Limite de crédit (TWD)",
    "sex": "Code sexe", "sex_label": "Sexe", "education": "Code études", "education_label": "Niveau d’études",
    "marriage": "Code situation matrimoniale", "marriage_label": "Situation matrimoniale", "age": "Âge (ans)",
    "default_next_month": "Cible observée", "default_label": "Défaut le mois suivant", "observed_default_label": "Défaut observé",
    "predicted_default_label": "Défaut prédit", "age_band": "Code tranche d’âge", "age_band_label": "Tranche d’âge",
    "credit_limit_band": "Tranche de limite de crédit", "credit_limit_band_order": "Ordre de tranche de crédit",
    "period_label": "Période", "month_index": "Ordre du mois", "payment_status": "Code statut paiement",
    "payment_status_label": "Statut de paiement", "bill_amount": "Montant facturé (TWD)", "payment_amount": "Montant remboursé (TWD)",
    "mean_bill": "Montant moyen facturé (TWD)", "mean_payment": "Montant moyen remboursé (TWD)",
    "mean_bill_amount": "Montant moyen facturé (TWD)", "mean_payment_amount": "Montant moyen remboursé (TWD)",
    "mean_payment_status": "Statut moyen de paiement", "clients": "Effectif clients", "client_months": "Mois clients",
    "distinct_clients": "Clients distincts", "observed_default_rate": "Taux de défaut observé",
    "default_rate": "Taux de défaut par tranche de crédit", "confusion_group": "Groupe de classification",
    "confusion_group_label": "Résultat de classification", "method": "Code de calibration", "method_label": "Méthode de calibration",
    "probability_default": "Probabilité de défaut", "predicted_default": "Code défaut prédit", "observed_default": "Code défaut observé",
    "mean_abs_shap": "Importance SHAP moyenne", "shap_rank": "Rang SHAP", "evaluation_fold": "Pli d’évaluation",
    "model_key": "Identifiant modèle", "artifact_sha256": "Empreinte SHA-256 du modèle", "created_at": "Date de création",
    "accuracy": "Accuracy", "precision": "Précision", "recall": "Recall", "f1": "F1-score", "f2": "F2-score", "specificity": "Spécificité", "fpr": "Taux de faux positifs",
    "roc_auc": "ROC-AUC", "average_precision": "Average Precision", "brier": "Brier", "log_loss": "Log Loss",
    "selected_threshold": "Seuil retenu", "threshold_basis": "Base du seuil", "tn": "Vrais négatifs", "fp": "Faux positifs",
    "fn": "Faux négatifs", "tp": "Vrais positifs", "feature_name": "Variable", "output_scope": "Portée des contributions",
    "positive_delay_month_count": "Mois avec retard", "max_positive_delay_months": "Retard maximal (mois)",
    "mean_status": "Statut moyen de paiement", "mean_limit": "Limite moyenne (TWD)", "median_limit": "Limite médiane (TWD)",
    "min_limit": "Limite minimale (TWD)", "max_limit": "Limite maximale (TWD)", "defaults": "Défauts observés",
    "feature_count": "Nombre de variables", "min_feature_count": "Minimum de variables", "max_feature_count": "Maximum de variables",
    "population_share": "Part de la population", "context": "Contexte d’évaluation", "prediction_id": "Identifiant de prédiction",
    "partition_name": "Partition d’évaluation", "calibration": "Calibration", "evaluation_method": "Méthode d’évaluation",
    "source_null_cells_by_row": "Cellules sources manquantes", "repeated_profile_rows": "Profils identiques répétés",
    "analysis_id": "Identifiant d’analyse", "client_id": "Identifiant client", "threshold": "Seuil de décision",
    "source_payload": "Données fournies", "result_payload": "Résultat d’analyse", "chronological_month": "Ordre chronologique",
}

MEASURE_LABELS = {
    "Nombre de clients": "Nombre de clients", "Défauts observés": "Défauts observés",
    "Clients sans défaut observé": "Clients sans défaut observé", "Taux de défaut observé": "Taux de défaut observé",
    "Limite moyenne (TWD)": "Limite moyenne (TWD)", "Limite totale (TWD)": "Limite totale (TWD)",
    "Montant facturé total (TWD)": "Montant facturé total (TWD)", "Montant remboursé total (TWD)": "Montant remboursé total (TWD)",
    "Ratio remboursé / facturé": "Ratio remboursé / facturé", "Mois client en retard": "Mois client en retard",
    "Part des mois en retard": "Part des mois en retard", "Effectif du segment de risque": "Effectif du segment de risque",
    "Taux de défaut pondéré par segment": "Taux de défaut pondéré par segment", "Effectif de la tranche de crédit": "Effectif de la tranche de crédit",
    "Taux de défaut de la tranche de crédit": "Taux de défaut par tranche de crédit", "Cas OOF RF-B brut": "Nombre de prédictions",
    "Vrais positifs OOF": "Vrais positifs OOF", "Vrais négatifs OOF": "Vrais négatifs OOF", "Faux positifs OOF": "Faux positifs OOF",
    "Faux négatifs OOF": "Faux négatifs OOF", "Accuracy OOF RF-B brut": "Accuracy OOF RF-B brut",
    "Précision OOF RF-B brut": "Précision OOF RF-B brut", "Recall OOF RF-B brut": "Recall OOF RF-B brut",
    "F1 OOF RF-B brut": "F1 OOF RF-B brut", "F2 OOF RF-B brut": "F2 OOF RF-B brut",
    "Taux de faux positifs OOF": "Taux de faux positifs OOF", "Spécificité OOF RF-B brut": "Spécificité OOF RF-B brut",
    "Probabilité OOF moyenne": "Probabilité OOF moyenne", "ROC-AUC moyen par pli": "ROC-AUC moyen par pli",
    "Précision moyenne par pli": "Average Precision moyen par pli", "Brier moyen par pli": "Brier moyen par pli",
    "Log Loss moyen par pli": "Log Loss moyen par pli", "Seuil moyen par pli": "Seuil moyen par pli",
    "Cellules source manquantes": "Cellules source manquantes", "Profils identiques conservés": "Profils identiques conservés",
    "Variables du modèle": "Variables du modèle",
}

PAGE_TITLES = ["Vue exécutive", "Analyse des clients", "Analyse financière", "Comportements de paiement", "Analyse du risque", "Performances Machine Learning", "IA explicable et erreurs", "Qualité et gouvernance"]
VISUAL_TITLES = [
    ["Portefeuille", "Défauts observés", "Factures et remboursements (TWD)", "Défaut par âge", "Niveau d’études"],
    ["Défaut par âge", "Clients par âge", "Défaut par profil", "Défaut par limite", "Sexe"],
    ["Factures et remboursements", "Montants selon le défaut", "Statut moyen de paiement", "Indicateurs financiers (TWD)", "Période"],
    ["Statut moyen", "Mois par statut", "Retards par période", "Retards selon le défaut", "Période"],
    ["Défaut par âge", "Clients par limite", "Classification RF-B", "Prédictions détaillées", "Calibration"],
    ["Comparaison des modèles OOF", "Indicateurs OOF du RF-B"],
    ["Importance SHAP", "Classification RF-B", "Erreurs de classification", "Résultat"],
    ["Indicateurs RF-B et portefeuille", "Registre des modèles", "Profils clients", "Qualité des données", "Modèle"],
]

# Each data-bound visual keeps the established count of five per page. Fields
# refer to presentation-view columns and explicit measures only.
PAGES_SPEC = [
    ("01 Vue exécutive", [
        ("cardVisual", "Data", [("Key Measures", x) for x in ("Nombre de clients", "Défauts observés", "Clients sans défaut observé", "Taux de défaut observé", "Limite moyenne (TWD)")]),
        ("donutChart", "Category", [("Client Profile", "default_label")], "Y", [("Key Measures", "Nombre de clients")]),
        ("lineChart", "Category", [("Monthly History", "period_label")], "Y", [("Monthly History", "bill_amount", "average"), ("Monthly History", "payment_amount", "average")]),
        ("clusteredBarChart", "Category", [("Client Profile", "age_band_label")], "Y", [("Key Measures", "Taux de défaut observé")], [("Key Measures", "Nombre de clients")]),
        ("slicer", "Values", [("Client Profile", "education_label")]),
    ]),
    ("02 Analyse des clients", [
        ("clusteredBarChart", "Category", [("Risk Profiles", "age_band_label")], "Y", [("Key Measures", "Taux de défaut pondéré par segment")], [("Risk Profiles", "clients", "sum")]),
        ("clusteredColumnChart", "Category", [("Risk Profiles", "age_band_label")], "Y", [("Risk Profiles", "clients", "sum")]),
        ("clusteredBarChart", "Category", [("Risk Profiles", "education_label"), ("Risk Profiles", "marriage_label")], "Y", [("Key Measures", "Taux de défaut pondéré par segment")], [("Risk Profiles", "clients", "sum")]),
        ("clusteredColumnChart", "Category", [("Client Profile", "credit_limit_band")], "Y", [("Key Measures", "Taux de défaut de la tranche de crédit")], [("Key Measures", "Nombre de clients")]),
        ("slicer", "Values", [("Client Profile", "sex_label")]),
    ]),
    ("03 Analyse financière", [
        ("lineChart", "Category", [("Financial Period Summary", "period_label")], "Y", [("Financial Period Summary", "mean_bill", "average"), ("Financial Period Summary", "mean_payment", "average")]),
        ("clusteredColumnChart", "Category", [("Financial Period Summary", "default_label")], "Y", [("Financial Period Summary", "mean_bill", "average"), ("Financial Period Summary", "mean_payment", "average")]),
        ("lineChart", "Category", [("Monthly History Summary", "period_label")], "Y", [("Monthly History Summary", "mean_payment_status", "average")]),
        ("cardVisual", "Data", [("Key Measures", x) for x in ("Montant facturé total (TWD)", "Montant remboursé total (TWD)", "Ratio remboursé / facturé", "Limite moyenne (TWD)")]),
        ("slicer", "Values", [("Financial Period Summary", "period_label")]),
    ]),
    ("04 Comportements de paiement", [
        ("lineChart", "Category", [("Monthly History Summary", "period_label")], "Y", [("Monthly History Summary", "mean_payment_status", "average")]),
        ("clusteredColumnChart", "Category", [("Payment Status Distribution", "payment_status_label")], "Y", [("Payment Status Distribution", "Mois clients")]),
        ("clusteredBarChart", "Category", [("Payment Status Distribution", "period_label")], "Y", [("Payment Status Distribution", "Mois clients")]),
        ("clusteredBarChart", "Category", [("Payment Status Distribution", "default_label")], "Y", [("Payment Status Distribution", "Mois clients")]),
        ("slicer", "Values", [("Payment Status Distribution", "period_label")]),
    ]),
    ("05 Analyse du risque", [
        ("clusteredBarChart", "Category", [("Risk Profiles", "age_band_label")], "Y", [("Key Measures", "Taux de défaut pondéré par segment")], [("Risk Profiles", "clients", "sum")]),
        ("clusteredBarChart", "Category", [("Client Profile", "credit_limit_band")], "Y", [("Key Measures", "Nombre de clients")]),
        ("clusteredColumnChart", "Category", [("OOF Predictions", "confusion_group_label")], "Y", [("Key Measures", "Cas OOF RF-B brut")]),
        ("tableEx", "Values", [("OOF Predictions", x) for x in ("id", "evaluation_fold", "probability_default", "predicted_default_label", "observed_default_label", "confusion_group_label")]),
        ("slicer", "Values", [("OOF Predictions", "method_label")]),
    ]),
    ("06 Performances Machine Learning", [
        ("tableEx", "Values", [("Model Comparison Summary", x) for x in ("model_key", "method_label", "accuracy", "precision", "recall", "f1", "f2", "specificity", "fpr", "roc_auc", "average_precision", "brier", "log_loss", "selected_threshold", "threshold_basis", "tn", "fp", "fn", "tp")]),
        ("cardVisual", "Data", [("Key Measures", x) for x in ("Accuracy OOF RF-B brut", "Précision OOF RF-B brut", "Recall OOF RF-B brut", "F1 OOF RF-B brut", "F2 OOF RF-B brut", "Taux de faux positifs OOF", "Spécificité OOF RF-B brut")]),
    ]),
    ("07 IA explicable et erreurs", [
        ("clusteredBarChart", "Category", [("SHAP Top 20", "feature_name")], "Y", [("SHAP Top 20", "Importance SHAP moyenne")]),
        ("donutChart", "Category", [("OOF Predictions", "confusion_group_label")], "Y", [("Key Measures", "Cas OOF RF-B brut")]),
        ("tableEx", "Values", [("OOF Predictions", x) for x in ("id", "evaluation_fold", "probability_default", "predicted_default_label", "observed_default_label", "confusion_group_label")]),
        ("slicer", "Values", [("OOF Predictions", "confusion_group_label")]),
    ]),
    ("08 Qualité et gouvernance", [
        ("cardVisual", "Data", [("Key Measures", "Nombre de clients"), ("Key Measures", "Cas OOF RF-B brut"), ("Key Measures", "ROC-AUC moyen par pli"), ("Key Measures", "Précision moyenne par pli")]),
        ("tableEx", "Values", [("Model Registry", x) for x in ("model_key", "artifact_sha256", "created_at")]),
        ("tableEx", "Values", [("Client Profile", x) for x in ("id", "default_label", "positive_delay_month_count", "max_positive_delay_months")]),
        ("cardVisual", "Data", [("Key Measures", x) for x in ("Profils identiques conservés", "Variables du modèle", "Cellules source manquantes")]),
        ("slicer", "Values", [("Model Registry", "model_key")]),
    ]),
]


def tid(value: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, "sba-uci-pbi/" + value).hex[:20]


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dax_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def data_type(pg_type: str) -> str:
    if pg_type in {"smallint", "integer", "bigint"}:
        return "int64"
    if pg_type in {"numeric", "double precision", "real"}:
        return "decimal"
    if pg_type in {"timestamp with time zone", "timestamp without time zone", "date"}:
        return "dateTime"
    if pg_type == "boolean":
        return "boolean"
    return "string"


def summarization(source: str, col: str, pg_type: str) -> str:
    numeric = {"smallint", "integer", "bigint", "numeric", "double precision", "real"}
    if pg_type not in numeric:
        return "none"
    if col in {"id", "client_id", "age", "sex", "education", "marriage", "month_index", "chronological_month", "credit_limit_band_order", "age_band", "payment_status", "default_next_month", "predicted_default", "evaluation_fold", "feature_count", "min_feature_count", "max_feature_count"}:
        return "none"
    averaged = {"mean_limit", "median_limit", "min_limit", "max_limit", "mean_bill_amount", "mean_payment_amount", "mean_payment_status", "mean_bill", "mean_payment", "mean_status", "observed_default_rate", "mean_abs_shap", "probability_default", "limit_bal", "payment_sum_to_bill_sum", "max_positive_delay_months", "roc_auc", "average_precision", "accuracy", "precision", "recall", "f1", "f2", "specificity", "fpr", "brier", "log_loss", "selected_threshold", "median_inner_threshold"}
    if col in averaged:
        return "average"
    return "sum"


def m_escape(value: str) -> str:
    return value.replace('"', '""')


def projection(table: str, prop: str, role: str, index: int) -> dict:
    field_key = "Measure" if role == "measure" else "Column"
    aggregate = None
    if isinstance(prop, tuple):
        prop, aggregate = prop
    if role != "measure":
        prop = COLUMN_LABELS.get(prop, prop)
    if aggregate:
        field = {"Aggregation": {"Expression": {"Column": {"Expression": {"SourceRef": {"Entity": table}}, "Property": prop}}, "Function": 1 if aggregate == "average" else 0}}
        legend = {"Montant moyen facturé (TWD)": "Facturé (TWD)", "Montant moyen remboursé (TWD)": "Remboursé (TWD)", "Montant facturé (TWD)": "Facturé (TWD)", "Montant remboursé (TWD)": "Remboursé (TWD)"}.get(prop, prop)
        native = f"{'Average' if aggregate == 'average' else 'Sum'} of {legend}"
        return {"field": field, "queryRef": f"{'Avg' if aggregate == 'average' else 'Sum'}({table}.{prop})", "nativeQueryRef": native, "active": True}
    return {
        "field": {field_key: {"Expression": {"SourceRef": {"Entity": table}}, "Property": prop}},
        "queryRef": f"{table}.{prop}", "nativeQueryRef": prop, "active": True,
    }


def visual_json(page_key: str, idx: int, spec: tuple, page_index: int) -> dict:
    vtype = spec[0]
    qs: dict = {}
    if vtype == "slicer":
        qs["Values"] = {"projections": [projection(t, p, "column", i) for i, (t, p) in enumerate(spec[2])]}
    elif vtype in {"cardVisual", "tableEx"}:
        role = spec[1]
        fields = spec[2]
        use_role = "measure" if vtype == "cardVisual" else "column"
        qs[role] = {"projections": [projection(t, p, use_role if t == "Key Measures" else "column", i) for i, (t, p) in enumerate(fields)]}
    else:
        cat_role, cats, val_role, vals = spec[1], spec[2], spec[3], spec[4]
        qs[cat_role] = {"projections": [projection(t, p, "column", i) for i, (t, p) in enumerate(cats)]}
        qs[val_role] = {"projections": [projection(t, p if t == "Key Measures" else (p, agg[0] if agg else "sum"), "measure" if t == "Key Measures" else "aggregation", i) for i, (t, p, *agg) in enumerate(vals)]}
        if len(spec) > 5:
            qs["Tooltips"] = {"projections": [projection(t, p if t == "Key Measures" else (p, agg[0] if agg else "sum"), "measure" if t == "Key Measures" else "aggregation", i) for i, (t, p, *agg) in enumerate(spec[5])]}
    # Consistent canvas: navigation rail 230px, header 100px, footer 28px.
    if page_index == 5:
        x, y, width, height = (260, 130, 1620, 250) if idx == 0 else (260, 710, 1620, 205)
    elif vtype == "slicer":
        x, y, width, height = 260, 122, (460 if page_index in (4, 6, 7) else 360), 78
    else:
        x = 260 + (idx % 2) * 820
        y = 225 + (idx // 2) * 350
        width, height = 790, (325 if idx < 2 else 350)
        if vtype == "cardVisual":
            height = 220
    title = VISUAL_TITLES[page_index][idx]
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.15.0/schema.json",
        "name": tid(f"{page_key}/visual/{idx}"),
        "position": {"x": x, "y": y, "z": idx, "height": height, "width": width, "tabOrder": idx},
        "visual": {"visualType": vtype, "query": {"queryState": qs},
                   **({"objects": {"data": [{"properties": {"mode": {"expr": {"Literal": {"Value": "'Dropdown'"}}}}}], "general": [{"properties": {}}]}} if vtype == "slicer" else {}),
                   "drillFilterOtherVisuals": True,
                   "visualContainerObjects": {"title": [{"properties": {"show": {"expr": {"Literal": {"Value": "true"}}},
                                                        "text": {"expr": {"Literal": {"Value": "'" + title + "'"}}}}}]},
                   "visualStyles": {"*": {"*": [{"fontFamily": "Segoe UI", "fontSize": 11}]}}}
    }


def textbox_visual(key: str, x: int, y: int, width: int, height: int, paragraphs: list[str], *, dark: bool = False) -> dict:
    runs = []
    for i, text in enumerate(paragraphs):
        if key.endswith("/header"):
            size = ["11px", "26px", "12px"][min(i, 2)]
            color = ["#287D8E", "#14283F", "#287D8E"][min(i, 2)]
            bold = i < 2
        elif key.endswith("/brand"):
            size = "21px" if i == 0 else "11px"
            color = "#14283F" if i == 0 else "#287D8E"
            bold = True
        else:
            size, color, bold = "10px", "#14283F", False
        runs.append({"textRuns": [{"value": text, "textStyle": {"fontFamily": "Segoe UI", "fontSize": size, "color": color, "fontWeight": "bold" if bold else "normal"}}], "horizontalTextAlignment": "left"})
    return {"$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.15.0/schema.json", "name": tid(key), "position": {"x": x, "y": y, "z": 9000, "height": height, "width": width, "tabOrder": 9000}, "visual": {"visualType": "textbox", "objects": {"general": [{"properties": {"paragraphs": runs}}]}}}


def navigation_button(key: str, label: str, target: str, index: int, active: bool) -> dict:
    literal = lambda value: {"expr": {"Literal": {"Value": value}}}
    bg = "#D4A853" if active else "#14283F"
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.15.0/schema.json",
        "name": tid(key), "position": {"x": 16, "y": 176 + index * 82, "z": 9200 + index, "height": 68, "width": 218, "tabOrder": 9200 + index},
        "visual": {"visualType": "actionButton", "objects": {
            "text": [{"properties": {"show": literal("true")}}, {"properties": {"text": literal("'" + label.replace("'", "''") + "'"), "fontFamily": literal("'Segoe UI'"), "fontSize": literal("12D"), "fontColor": {"solid": {"color": literal("'#14283F'" if active else "'#FFFFFF'")}}, "horizontalAlignment": literal("'left'")}, "selector": {"id": "default"}}],
            "fill": [{"properties": {"show": literal("true")}}, {"properties": {"fillColor": {"solid": {"color": literal("'" + bg + "'")}}}, "selector": {"id": "default"}}],
            "shape": [{"properties": {"tileShape": literal("'rectangle'")}}, {"properties": {"tileShape": literal("'rectangle'")}, "selector": {"id": "default"}}],
        }, "visualContainerObjects": {"visualLink": [{"properties": {"show": literal("true"), "type": literal("'PageNavigation'"), "navigationSection": literal("'" + target + "'"), "tooltip": literal("'Ouvrir " + label.replace("'", "''") + "'")}}]}}
    }


def page_chrome(page_id: str, page_i: int, page_ids: list[str]) -> list[dict]:
    page_name = PAGES_SPEC[page_i][0]
    subtitle = ["Synthèse du portefeuille et indicateurs clés", "Profils démographiques et segmentation des clients", "Évolution des montants facturés et remboursés", "Historique mensuel des statuts de paiement", "Segmentation des profils et erreurs de prédiction", "Résultats de validation croisée imbriquée groupée", "Contributions SHAP et erreurs OOF du modèle", "Provenance, qualité des données et gouvernance"][page_i]
    items = [textbox_visual(f"page/{page_id}/header", 260, 16, 1630, 96, ["SMART BANKING ANALYTICS", page_name, subtitle]),
             textbox_visual(f"page/{page_id}/footer", 260, 1032, 1625, 30, [f"Source : UCI Machine Learning Repository — Taiwan | Montants en TWD | Page {page_i+1}/8"]),
             textbox_visual(f"page/{page_id}/brand", 16, 20, 218, 120, ["SMART BANKING", "ANALYTICS · UCI Taiwan"])]
    for nav_i, (nav_title, target) in enumerate(zip(PAGE_TITLES, page_ids)):
        items.append(navigation_button(f"page/{page_id}/nav/{nav_i}", f"{nav_i+1:02d}   {nav_title}", target, nav_i, nav_i == page_i))
    return items


IMAGE_ASSETS = ["roc_oof_fr.png", "precision_recall_oof_fr.png", "calibration_oof_fr.png", "shap_beeswarm_raw.png"]


def image_visual(page_id: str, page_i: int, idx: int, filename: str, title: str) -> dict:
    if page_i == 5:
        x, y, width, height = [(260, 410, 520, 285), (800, 410, 520, 285), (1340, 410, 520, 285)][idx]
    else:
        x, y, width, height = (1080, 575, 790, 340)
    return {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.15.0/schema.json",
        "name": tid(f"page/{page_id}/image/{idx}"),
        "position": {"x": x, "y": y, "z": 500 + idx, "height": height, "width": width, "tabOrder": 500 + idx},
        "visual": {
            "visualType": "image",
            "objects": {"general": [{"properties": {"imageUrl": {"expr": {"ResourcePackageItem": {"PackageName": "RegisteredResources", "PackageType": 1, "ItemName": filename}}}}}]},
            "visualContainerObjects": {"title": [{"properties": {
                "show": {"expr": {"Literal": {"Value": "true"}}},
                "text": {"expr": {"Literal": {"Value": "'" + title + "'"}}},
            }}]},
        },
    }


def cached_fields() -> dict[str, list[tuple[str, str]]]:
    """Use the last generated TMDL schema when PostgreSQL is unreachable.

    This mode can author PBIR bindings but never claims a current SQL refresh.
    Known additive presentation columns are inferred from our checked-in SQL.
    """
    result: dict[str, list[tuple[str, str]]] = {}
    for display, source in SOURCES.items():
        path = TABLES / f"{display}.tmdl"
        text = path.read_text(encoding="utf-8")
        pairs = []
        for match in re.finditer(r"\bcolumn\s+'?([^'\r\n]+)'?\s*\n(.*?)(?=\n\s*column\s|\n\s*partition\s)", text, re.S):
            body = match.group(2)
            source_match = re.search(r"sourceColumn:\s*(\S+)", body)
            type_match = re.search(r"dataType:\s*(\S+)", body)
            if source_match and type_match:
                pgtype = {"int64":"integer", "decimal":"numeric", "dateTime":"timestamp without time zone", "string":"text", "boolean":"boolean"}.get(type_match.group(1), "text")
                pairs.append((source_match.group(1), pgtype))
        if not pairs:
            raise RuntimeError(f"No cached source schema for {display}")
        result[source] = pairs
    additions = POWERQUERY_ADDITIONS
    for source, cols in additions.items():
        if source in result:
            existing = {col for col, _ in result[source]}
            result[source].extend((c, t) for c, t in cols if c not in existing)
    return result


POWERQUERY_ADDITIONS = {
    "v_client_profile": [("sex_label","text"),("education_label","text"),("marriage_label","text"),("default_label","text"),("age_band_label","text"),("credit_limit_band","text"),("credit_limit_band_order","smallint")],
    "monthly_history": [("payment_status_label","text"),("chronological_month","smallint")],
    "v_oof_predictions": [("method_label","text"),("observed_default_label","text"),("confusion_group_label","text"),("predicted_default_label","text")],
    "v_default_distribution": [("default_label","text")],
    "v_risk_profiles": [("sex_label","text"),("education_label","text"),("marriage_label","text"),("age_band_label","text")],
    "v_payment_status_distribution": [("payment_status_label","text"),("default_label","text"),("chronological_month","smallint")],
    "v_payment_financials": [("default_label","text"),("chronological_month","smallint")],
    "v_monthly_payment_history": [("chronological_month","smallint")],
    "v_model_metric_detail": [("method_label","text")], "v_model_metric_comparison": [("method_label","text")],
    "v_model_metric_folds": [("method_label","text")],
}


def add_m_fields(fields: dict[str, list[tuple[str, str]]]) -> dict[str, list[tuple[str, str]]]:
    for source, cols in POWERQUERY_ADDITIONS.items():
        if source in fields:
            current = {col for col, _ in fields[source]}
            fields[source].extend((col, pgtype) for col, pgtype in cols if col not in current)
    return fields


def powerquery_m(table: str, source: str) -> str:
    """Return safe, additive presentation labels within Power Query."""
    exprs = {
        "v_client_profile": [
            ("sex_label", 'if [sex] = 1 then "Homme" else if [sex] = 2 then "Femme" else "Code non documenté (" & Text.From([sex]) & ")"', "type text"),
            ("education_label", 'if [education] = 1 then "Études supérieures" else if [education] = 2 then "Université" else if [education] = 3 then "Lycée" else if [education] = 4 then "Autres" else if [education] = 5 then "Inconnu (code UCI 5)" else if [education] = 6 then "Inconnu (code UCI 6)" else "Code non documenté (" & Text.From([education]) & ")"', "type text"),
            ("marriage_label", 'if [marriage] = 1 then "Marié(e)" else if [marriage] = 2 then "Célibataire" else if [marriage] = 3 then "Autre" else "Code non documenté (" & Text.From([marriage]) & ")"', "type text"),
            ("default_label", 'if [default_next_month] = 1 then "Défaut le mois suivant" else if [default_next_month] = 0 then "Sans défaut le mois suivant" else "Code non documenté"', "type text"),
            ("age_band_label", 'if [age_band] = 1 then "18–28 ans" else if [age_band] = 2 then "29–38 ans" else if [age_band] = 3 then "39–48 ans" else if [age_band] = 4 then "49–59 ans" else if [age_band] = 5 then "60–69 ans" else if [age_band] = 6 then "70–79 ans" else "Âge hors des bornes"', "type text"),
            ("credit_limit_band", 'if [limit_bal] <= 50000 then "≤ 50 000 TWD" else if [limit_bal] <= 100000 then "50 001–100 000 TWD" else if [limit_bal] <= 200000 then "100 001–200 000 TWD" else if [limit_bal] <= 500000 then "200 001–500 000 TWD" else "> 500 000 TWD"', "type text"),
            ("credit_limit_band_order", 'if [limit_bal] <= 50000 then 1 else if [limit_bal] <= 100000 then 2 else if [limit_bal] <= 200000 then 3 else if [limit_bal] <= 500000 then 4 else 5', "Int64.Type"),
        ],
        "monthly_history": [
            ("payment_status_label", 'if [payment_status] = -1 then "Paiement à temps" else if [payment_status] >= 1 and [payment_status] <= 8 then "Retard de " & Text.From([payment_status]) & " mois" else if [payment_status] = 9 then "Retard de 9 mois ou plus" else "Code non documenté (" & Text.From([payment_status]) & ")"', "type text"),
            ("chronological_month", "[month_index]", "Int64.Type"),
        ],
        "v_default_distribution": [("default_label", 'if [default_next_month] = 1 then "Défaut le mois suivant" else if [default_next_month] = 0 then "Sans défaut le mois suivant" else "Code non documenté"', "type text")],
        "v_risk_profiles": [
            ("sex_label", 'if [sex] = 1 then "Homme" else if [sex] = 2 then "Femme" else "Code non documenté (" & Text.From([sex]) & ")"', "type text"),
            ("education_label", 'if [education] = 1 then "Études supérieures" else if [education] = 2 then "Université" else if [education] = 3 then "Lycée" else if [education] = 4 then "Autres" else if [education] = 5 then "Inconnu (code UCI 5)" else if [education] = 6 then "Inconnu (code UCI 6)" else "Code non documenté (" & Text.From([education]) & ")"', "type text"),
            ("marriage_label", 'if [marriage] = 1 then "Marié(e)" else if [marriage] = 2 then "Célibataire" else if [marriage] = 3 then "Autre" else "Code non documenté (" & Text.From([marriage]) & ")"', "type text"),
            ("age_band_label", 'if [age_band] = 1 then "18–28 ans" else if [age_band] = 2 then "29–38 ans" else if [age_band] = 3 then "39–48 ans" else if [age_band] = 4 then "49–59 ans" else if [age_band] = 5 then "60–69 ans" else if [age_band] = 6 then "70–79 ans" else "Âge hors des bornes"', "type text"),
        ],
        "v_payment_status_distribution": [
            ("payment_status_label", 'if [payment_status] = -1 then "Paiement à temps" else if [payment_status] >= 1 and [payment_status] <= 8 then "Retard de " & Text.From([payment_status]) & " mois" else if [payment_status] = 9 then "Retard de 9 mois ou plus" else "Code non documenté (" & Text.From([payment_status]) & ")"', "type text"),
            ("default_label", 'if [default_next_month] = 1 then "Défaut le mois suivant" else if [default_next_month] = 0 then "Sans défaut le mois suivant" else "Code non documenté"', "type text"),
            ("chronological_month", "[month_index]", "Int64.Type"),
        ],
        "v_monthly_payment_history": [("chronological_month", "[month_index]", "Int64.Type")],
        "v_payment_financials": [
            ("default_label", 'if [default_next_month] = 1 then "Défaut le mois suivant" else if [default_next_month] = 0 then "Sans défaut le mois suivant" else "Code non documenté"', "type text"),
            ("chronological_month", "Number.FromText(Text.End([period_label], 2))", "Int64.Type"),
        ],
    }
    # Method names are shown in French only when their exact token is documented.
    method_expr = 'if Text.EndsWith([model_key], "-raw") then "Sans calibration" else if Text.EndsWith([model_key], "-sigmoid") then "Sigmoïde" else if Text.EndsWith([model_key], "-isotonic") then "Isotonique" else "Méthode : " & Text.From([method])'
    if table in {"OOF Predictions", "Model Metrics", "Model Comparison Summary", "Model Fold Metrics"}:
        exprs[table] = [("method_label", method_expr, "type text")]
    if table == "OOF Predictions":
        exprs[table] += [
            ("observed_default_label", 'if [observed_default] = 1 then "Défaut le mois suivant" else if [observed_default] = 0 then "Sans défaut le mois suivant" else "Code non documenté"', "type text"),
            ("predicted_default_label", 'if [predicted_default] = 1 then "Défaut prédit" else if [predicted_default] = 0 then "Sans défaut prédit" else "Code non documenté"', "type text"),
            ("confusion_group_label", 'if [confusion_group] = "TP" then "Vrai positif" else if [confusion_group] = "TN" then "Vrai négatif" else if [confusion_group] = "FP" then "Faux positif" else "Faux négatif"', "type text"),
        ]
    if table == "SHAP Global":
        # Read the base table directly. This avoids evaluating the PostgreSQL
        # presentation view that Power BI Desktop reported as cyclic during refresh.
        steps = [
            f'    Source = PostgreSQL.Database("127.0.0.1:5432", "{DB}", [CreateNavigationProperties=false])',
            '    Data = Value.NativeQuery(Source, "SELECT feature_name, mean_abs_shap, output_scope FROM uci_taiwan.shap_importance", null, [EnableFolding=true])',
        ]
    else:
        steps = [f'    Source = PostgreSQL.Database("127.0.0.1:5432", "{DB}")', f'    Data = Source{{[Schema="{SCHEMA}",Item="{m_escape(source)}"]}}[Data]']
    prior = "Data"
    safe_integer_columns = {
        "Client Profile": ["id", "sex", "education", "marriage", "age", "default_next_month", "age_band", "positive_delay_month_count"],
        "Payment Status Distribution": ["month_index", "payment_status", "default_next_month", "client_months", "distinct_clients"],
    }.get(table, [])
    if safe_integer_columns:
        safe_transform = ", ".join(
            '{"' + col + '", each if _ = null then null else let n = Number.FromText(Text.From(_), "en-US") in if Number.RoundDown(n) = n then Int64.From(n) else error "Valeur non entière dans ' + col + '", Int64.Type}'
            for col in safe_integer_columns
        )
        steps.append(f"    EntiersSurs = Table.TransformColumns(Data, {{{safe_transform}}})")
        prior = "EntiersSurs"
    for n, (name, expr, typ) in enumerate(exprs.get(table, exprs.get(source, [])), 1):
        step = f"Étape{n}"
        steps.append(f'    {step} = Table.AddColumn({prior}, "{name}", each {expr}, {typ})')
        prior = step
    return "let\n" + ",\n".join(steps) + f"\nin\n    {prior}"


def build(offline_cache: bool = False) -> None:
    load_dotenv(ROOT / ".env")
    url = os.getenv("DATABASE_URL", "").replace("postgresql+psycopg://", "postgresql://", 1)
    if not url and not offline_cache:
        raise RuntimeError("DATABASE_URL absent; no credentials are embedded in the PBIP.")
    if offline_cache:
        inventory_path = OUT / "source_inventory.json"
        previous = json.loads(inventory_path.read_text(encoding="utf-8"))
        fields = cached_fields()
        portfolio = (previous["sql_verified"]["clients"], previous["sql_verified"]["defaults"], previous["sql_verified"]["default_rate"])
        monthly_count = previous["sql_verified"]["monthly_history"]
        oof_count = previous["sql_verified"]["oof_predictions"]
        source_rows = {"v_client_profile":portfolio[0], "monthly_history":monthly_count, "v_oof_predictions":oof_count}
    else:
      with psycopg.connect(url, connect_timeout=8) as conn, conn.cursor() as cur:
        cur.execute("SELECT table_name,column_name,data_type FROM information_schema.columns WHERE table_schema=%s ORDER BY table_name,ordinal_position", (SCHEMA,))
        dbcols = cur.fetchall()
        available = {table for table, _, _ in dbcols}
        missing = sorted(set(SOURCES.values()) - available)
        if missing:
            raise RuntimeError(f"Missing PostgreSQL sources: {missing}")
        fields = add_m_fields({table: [(col, typ) for t, col, typ in dbcols if t == table] for table in SOURCES.values()})
        # SQL checks make key grains explicit before writing the model.
        cur.execute("SELECT clients,defaults,default_rate FROM uci_taiwan.v_portfolio")
        portfolio = cur.fetchone()
        cur.execute("SELECT count(*) FROM uci_taiwan.monthly_history")
        monthly_count = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM uci_taiwan.v_oof_predictions")
        oof_count = cur.fetchone()[0]
        # Force PostgreSQL to evaluate every projected column before writing a
        # PBIP. COUNT(*) alone can let the planner skip an invalid view cast.
        source_rows = {}
        for source in SOURCES.values():
            cur.execute(f'SELECT * FROM uci_taiwan."{source}"')
            count = 0
            while batch := cur.fetchmany(4096):
                count += len(batch)
            source_rows[source] = count
        if source_rows["v_client_profile"] != portfolio[0]:
            raise RuntimeError("Client Profile view row count does not match the portfolio grain.")
        if source_rows["monthly_history"] != monthly_count or source_rows["v_oof_predictions"] != oof_count:
            raise RuntimeError("Power BI source preflight returned inconsistent fact row counts.")

    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (MODEL / "definition").mkdir(parents=True, exist_ok=True)
    (REPORT / "definition").mkdir(parents=True, exist_ok=True)
    PAGES.mkdir(parents=True, exist_ok=True)
    # PBIP files are JSON despite the .pbip suffix.
    (OUT / "Smart_Banking_Analytics_UCI.pbip").write_text(json.dumps({"version": "1.0", "artifacts": [{"report": {"path": "Smart_Banking_Analytics_UCI.Report"}}], "settings": {"enableAutoRecovery": True}}, indent=2) + "\n", encoding="utf-8")
    (REPORT / ".platform").write_text('{"$schema":"https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json","metadata":{"type":"Report","displayName":"Smart Banking Analytics UCI"},"config":{"version":"2.0","logicalId":"' + str(uuid.uuid4()) + '"}}\n', encoding="utf-8")
    (MODEL / ".platform").write_text('{"$schema":"https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json","metadata":{"type":"SemanticModel","displayName":"Smart Banking Analytics UCI"},"config":{"version":"2.0","logicalId":"' + str(uuid.uuid4()) + '"}}\n', encoding="utf-8")
    write_json(MODEL / "definition.pbism", {"$schema":"https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json","version":"4.2","settings":{}})
    write_json(REPORT / "definition.pbir", {"$schema":"https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json","version":"4.0","datasetReference":{"byPath":{"path":"../Smart_Banking_Analytics_UCI.SemanticModel"}}})
    theme = {"name":"Smart Banking Analytics UCI","dataColors":["#16866B","#C75B63","#287D8E","#D4A853","#14283F"],"background":"#F4F6FA","foreground":"#14283F","tableAccent":"#287D8E","good":"#16866B","neutral":"#D4A853","bad":"#C75B63","maximum":"#C75B63","center":"#D4A853","minimum":"#16866B","null":"#14283F","visualStyles":{"cardVisual":{"*": [{"value": [{"labelDisplayUnits":0,"fontFamily":"Segoe UI","fontSize":24,"fontColor":{"solid":{"color":"#14283F"}}}],"label":[{"fontFamily":"Segoe UI","fontSize":11,"wordWrap":True,"fontColor":{"solid":{"color":"#14283F"}}}],"cardCalloutArea":[{"show":True,"rectangleRoundedCurve":8}]}]},"*":{"*": [{"title": [{"fontFamily":"Segoe UI","fontSize":15,"fontColor":{"solid":{"color":"#14283F"}}}]}]}}}
    write_json(REPORT / "StaticResources" / "RegisteredResources" / THEME_NAME, theme)
    write_json(REPORT / "definition" / "report.json", {"$schema":"https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/3.4.0/schema.json","themeCollection":{"baseTheme":{"name":"Fluent2-CY26SU11","reportVersionAtImport":{"visual":"2.15.0","report":"3.4.0","page":"2.3.1"},"type":"SharedResources"},"customTheme":{"name":THEME_NAME,"reportVersionAtImport":{"visual":"2.15.0","report":"3.4.0","page":"2.3.1"},"type":"RegisteredResources"}},"objects":{},"resourcePackages":[{"name":"SharedResources","type":"SharedResources","items":[{"name":"Fluent2-CY26SU11","path":"BaseThemes/Fluent2-CY26SU11.json","type":"BaseTheme"}]},{"name":"RegisteredResources","type":"RegisteredResources","items":[{"name":THEME_NAME,"path":THEME_NAME,"type":"CustomTheme"}]}],"settings":{"useEnhancedTooltips":True,"defaultDrillFilterOtherVisuals":True}})
    report_path = REPORT / "definition" / "report.json"
    report_meta = json.loads(report_path.read_text(encoding="utf-8"))
    resource_items = report_meta["resourcePackages"][1]["items"]
    for asset in IMAGE_ASSETS:
        destination = REPORT / "StaticResources" / "RegisteredResources" / asset
        if not destination.is_file():
            source_asset = OUT / "StaticResources" / "RegisteredResources" / asset
            if source_asset.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_asset, destination)
        if not destination.is_file():
            raise RuntimeError(f"Required real evaluation figure is missing: {asset}")
        if not any(item.get("name") == asset for item in resource_items):
            resource_items.append({"name": asset, "path": asset, "type": "Image"})
    write_json(report_path, report_meta)
    write_json(REPORT / "definition" / "version.json", {"$schema":"https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json","version":"2.0.0"})
    (MODEL / "definition" / "database.tmdl").write_text("database\n\tcompatibilityLevel: 1606\n", encoding="utf-8")
    tables_tmdl = []
    model_refs = []
    for display, source in SOURCES.items():
        table = display
        model_refs.append("ref table " + dax_quote(table))
        lines = [f"table {dax_quote(table)}", f"\tlineageTag: {uuid.uuid4()}", ""]
        for col, pgtype in fields[source]:
            display = COLUMN_LABELS.get(col, col)
            lines.extend([f"\tcolumn {dax_quote(display)}", f"\t\tdataType: {data_type(pgtype)}", f"\t\tsummarizeBy: {summarization(source, col, pgtype)}"])
            if col in {"sex", "education", "marriage", "default_next_month", "age_band", "payment_status", "predicted_default", "observed_default", "credit_limit_band_order", "chronological_month"}:
                lines.append("\t\tisHidden: true")
            if col in {"limit_bal", "bill_amount", "payment_amount", "mean_bill", "mean_payment", "mean_bill_amount", "mean_payment_amount", "mean_limit", "median_limit", "min_limit", "max_limit"}:
                lines.append('\t\tformatString: #,##0 "TWD"')
            elif col in {"observed_default_rate", "default_rate", "population_share", "probability_default"}:
                lines.append("\t\tformatString: 0.00%")
            elif col in {"roc_auc", "average_precision", "brier", "log_loss", "mean_abs_shap"}:
                lines.append("\t\tformatString: 0.0000")
            lines.extend([f"\t\tlineageTag: {uuid.uuid4()}", f"\t\tsourceColumn: {col}", ""])
            sort_col = {"age_band_label": "age_band", "education_label": "education", "marriage_label": "marriage", "sex_label": "sex", "default_label": "default_next_month", "observed_default_label": "observed_default", "predicted_default_label": "predicted_default", "confusion_group_label": "confusion_group", "credit_limit_band": "credit_limit_band_order", "period_label": "chronological_month", "payment_status_label": "payment_status"}.get(col)
            if sort_col and sort_col in {field for field, _ in fields[source]}:
                # TMDL sortByColumn points to the displayed field name.
                label = COLUMN_LABELS.get(sort_col, sort_col)
                lines.insert(len(lines) - 2, f"\t\tsortByColumn: {dax_quote(label)}")
        nav = source
        m_code = powerquery_m(table, nav)
        lines.extend([f"\tpartition {dax_quote(table)} = m", "\t\tmode: import", "\t\tsource ="] + ["\t\t\t\t    " + line for line in m_code.splitlines()] + ["", "\tannotation PBI_ResultType = Table", ""])
        (TABLES / f"{table}.tmdl").parent.mkdir(parents=True, exist_ok=True)
        (TABLES / f"{table}.tmdl").write_text("\n".join(lines), encoding="utf-8")
        tables_tmdl.append(table)
    # Preserve the existing UCI analysis-history table as the 19th PostgreSQL
    # source table; it is intentionally separate from the 18 BI projections.
    app_table = "Historique des analyses"
    legacy_app = TABLES / "Application Analyses.tmdl"
    localized_app = TABLES / f"{app_table}.tmdl"
    if legacy_app.exists() and not localized_app.exists():
        legacy_app.rename(localized_app)
    app_cols = [
        ("analysis_id", "string", "none"), ("client_id", "int64", "none"), ("model_key", "string", "none"),
        ("probability_default", "decimal", "average"), ("predicted_default", "int64", "none"),
        ("threshold", "decimal", "none"), ("source_payload", "string", "none"),
        ("result_payload", "string", "none"), ("created_at", "dateTime", "none"),
    ]
    app_lines = [f"table {dax_quote(app_table)}", f"\tlineageTag: {uuid.uuid4()}", ""]
    app_labels = {"analysis_id":"Identifiant d’analyse", "client_id":"Identifiant client", "model_key":"Identifiant modèle", "probability_default":"Probabilité de défaut", "predicted_default":"Code défaut prédit", "threshold":"Seuil de décision", "source_payload":"Données fournies", "result_payload":"Résultat d’analyse", "created_at":"Date de création"}
    for col, typ, summarize in app_cols:
        app_lines += [f"\tcolumn {dax_quote(app_labels[col])}", f"\t\tdataType: {typ}", f"\t\tsummarizeBy: {summarize}"]
        if col == "probability_default": app_lines.append("\t\tformatString: 0.00%")
        app_lines += [f"\t\tlineageTag: {uuid.uuid4()}", f"\t\tsourceColumn: {col}", ""]
    app_lines += [f"\tpartition {dax_quote(app_table)} = m", "\t\tmode: import", "\t\tsource =", "\t\t\t\tlet", f'\t\t\t\t    Source = PostgreSQL.Database("127.0.0.1:5432", "{DB}"),', f'\t\t\t\t    Data = Source{{[Schema="{SCHEMA}",Item="app_analyses"]}}[Data]', "\t\t\t\tin", "\t\t\t\t    Data", "", "\tannotation PBI_ResultType = Table", ""]
    (TABLES / f"{app_table}.tmdl").write_text("\n".join(app_lines), encoding="utf-8")
    tables_tmdl.append(app_table)
    model_refs.append("ref table " + dax_quote(app_table))
    # DAX measures live in a disconnected measure table; facts never join each other.
    measure_lines = ["table 'Key Measures'", f"\tlineageTag: {uuid.uuid4()}", ""]
    for name, expression, fmt in MEASURES:
        measure_lines += [f"\tmeasure {dax_quote(name)} = {expression}", f"\t\tformatString: {fmt}", f"\t\tlineageTag: {uuid.uuid4()}", ""]
    (TABLES / "Key Measures.tmdl").write_text("\n".join(measure_lines), encoding="utf-8")
    model_refs.append("ref table 'Key Measures'")
    model_lines = ["model Model", "\tculture: fr-FR", "\tdefaultPowerBIDataSourceVersion: powerBI_V3", "\tsourceQueryCulture: fr-MA", "\tvalueFilterBehavior: independent", "\nannotation PBI_QueryOrder = [" + ", ".join(json.dumps(x, ensure_ascii=False) for x in tables_tmdl + ["Key Measures"]) + "]", ""] + model_refs + ["", "ref cultureInfo fr-FR", ""]
    (MODEL / "definition" / "model.tmdl").write_text("\n".join(model_lines), encoding="utf-8")
    rels = []
    def relation(source_table: str, source_col: str, target_table: str, target_col: str) -> None:
        rels.append(f"relationship {uuid.uuid4()}\n\tfromColumn: {dax_quote(source_table)}.{dax_quote(source_col)}\n\ttoColumn: {dax_quote(target_table)}.{dax_quote(target_col)}\n")
    relation("Monthly History", "Identifiant client", "Client Profile", "Identifiant client")
    relation("OOF Predictions", "Identifiant client", "Client Profile", "Identifiant client")
    relation("OOF Predictions", "Identifiant modèle", "Model Registry", "Identifiant modèle")
    relation("Model Metrics", "Identifiant modèle", "Model Registry", "Identifiant modèle")
    (MODEL / "definition" / "relationships.tmdl").write_text("\n".join(rels), encoding="utf-8")
    # Eight native PBIR pages, 40 data-bound visuals plus navigation chrome.
    page_order = [tid("page/" + page_name) for page_name, _ in PAGES_SPEC]
    for page_i, (page_name, specs) in enumerate(PAGES_SPEC):
        pid = page_order[page_i]
        page_dir = PAGES / pid
        write_json(page_dir / "page.json", {"$schema":"https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.1.0/schema.json","name":pid,"displayName":page_name,"displayOption":"FitToPage","height":1080,"width":1920,"pageBinding":{"name":tid("binding/"+pid),"type":"Default","parameters":[]}})
        chrome = page_chrome(pid, page_i, page_order)
        for obj in chrome:
            write_json(page_dir / "visuals" / obj["name"] / "visual.json", obj)
        for vi, spec in enumerate(specs):
            vis = visual_json(pid, vi, spec, page_i)
            write_json(page_dir / "visuals" / f"{vis['name']}" / "visual.json", vis)
        images = IMAGE_ASSETS[:3] if page_i == 5 else IMAGE_ASSETS[3:] if page_i == 6 else []
        image_titles = ["Courbe ROC — prédictions OOF", "Courbe précision–rappel — prédictions OOF", "Calibration des probabilités OOF"] if page_i == 5 else ["SHAP global — forêt aléatoire brute"]
        for image_i, (filename, title) in enumerate(zip(images, image_titles)):
            obj = image_visual(pid, page_i, image_i, filename, title)
            write_json(page_dir / "visuals" / obj["name"] / "visual.json", obj)
    write_json(PAGES / "pages.json", {"$schema":"https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.1.0/schema.json","pageOrder":page_order,"activePageName":page_order[0]})
    inventory = {"schema":SCHEMA,"database":DB,"postgres_host":"127.0.0.1:5432","sources":SOURCES,"relationships":[["Monthly History.Identifiant client","Client Profile.Identifiant client"],["OOF Predictions.Identifiant client","Client Profile.Identifiant client"],["OOF Predictions.Identifiant modèle","Model Registry.Identifiant modèle"],["Model Metrics.Identifiant modèle","Model Registry.Identifiant modèle"]],"measure_count":len(MEASURES),"page_count":len(PAGES_SPEC),"data_visual_count":sum(len(x[1]) for x in PAGES_SPEC),"image_visual_count":4,"analytical_visual_count":sum(len(x[1]) for x in PAGES_SPEC)+4,"total_visual_count":sum(len(x[1]) for x in PAGES_SPEC)+4+len(PAGES_SPEC)*11,"semantic_table_count":len(SOURCES)+2,"sql_verified":{"clients":portfolio[0],"defaults":portfolio[1],"default_rate":float(portfolio[2]),"monthly_history":monthly_count,"oof_predictions":oof_count},"schema_verification":"verified_live_postgresql" if not offline_cache else "cached_prior_inventory_only; current SQL connectivity and view shape not verified","money_unit_note":"NT dollars (TWD), as documented by the UCI dataset source."}
    write_json(OUT / "source_inventory.json", inventory)
    print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-cache", action="store_true", help="Build PBIR using the last verified source inventory and TMDL schema; does not refresh or verify PostgreSQL.")
    build(offline_cache=parser.parse_args().offline_cache)

