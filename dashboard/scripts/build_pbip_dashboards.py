"""Idempotently extend the existing Smart Banking Analytics PBIP report.

The report PBIR and semantic model TMDL are cloned/extended from the project
created by Power BI Desktop. The original PBIX is never opened for writing.
"""
from __future__ import annotations

import csv
import copy
import json
import re
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "dashboard"
PROJECT = DASHBOARD / "Smart_Banking_Analytics_Project"
REPORT = PROJECT / "Smart_Banking_Analytics.Report"
MODEL = PROJECT / "Smart_Banking_Analytics.SemanticModel"
DEFINITION = REPORT / "definition"
PAGES_DIR = DEFINITION / "pages"
TABLES_DIR = MODEL / "definition" / "tables"
BACKUP = DASHBOARD / "backups" / "Smart_Banking_Analytics_Project_pre_automation_20261202"

CLIENT = "bi dim_client"
APP = "bi fact_credit_application"
PROFILE = "bi v_customer_financial_profile"
PRED = "bi fact_credit_prediction"
MODEL_DIM = "bi dim_model"
METRICS = "bi fact_model_metrics"
PAYMENT = "bi fact_repayment"
HISTORY = "bi fact_credit_history"
BUREAU = "bi fact_bureau_monthly"
EXPLAIN = "bi fact_prediction_explanation"
MODEL_COMPARISON = "S6 Model Comparison Validation"
MODEL_CALIBRATION = "S6 Calibration Validation"
SHAP_GLOBAL = "S6 SHAP Global"

SKIP_EQUIVALENTS = {
    "Clients": "Nombre de clients",
    "Demandes": "Nombre de demandes",
    "Montant total demande (MAD)": "Montant total des crédits",
    "Montant moyen demande (MAD)": "Montant moyen des crédits",
    "Taux de defaut observe": "Taux de défaut",
    "Dossiers evalues": "Dossiers évalués",
}

EXTRA_MEASURES = [
    ("Dette moyenne (MAD)", "AVERAGE('bi v_customer_financial_profile'[existing_debt_mad])", "#,##0.00"),
    ("Épargne moyenne (MAD)", "AVERAGE('bi v_customer_financial_profile'[savings_mad])", "#,##0.00"),
    ("Taux de defaut observe portefeuille", "CALCULATE([Taux de défaut], REMOVEFILTERS('bi fact_credit_prediction'))", "0.00%"),
    ("Accuracy test finale", "CALCULATE(AVERAGE('bi fact_model_metrics'[accuracy]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.00%"),
    ("Precision test finale", "CALCULATE(AVERAGE('bi fact_model_metrics'[precision_default]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.00%"),
    ("Recall test final", "CALCULATE(AVERAGE('bi fact_model_metrics'[recall_default]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.00%"),
    ("F1 test final", "CALCULATE(AVERAGE('bi fact_model_metrics'[f1_score]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.00%"),
    ("F2 test final", "CALCULATE(AVERAGE('bi fact_model_metrics'[f2_score]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.00%"),
    ("ROC AUC test final", "CALCULATE(AVERAGE('bi fact_model_metrics'[roc_auc]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.0000"),
    ("PR AUC test final", "CALCULATE(AVERAGE('bi fact_model_metrics'[pr_auc]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.0000"),
    ("Brier test final", "CALCULATE(AVERAGE('bi fact_model_metrics'[brier_score]), 'bi fact_model_metrics'[partition_name] = \"test\")", "0.0000"),
    ("SHAP moyen absolu", "AVERAGEX('bi fact_prediction_explanation', ABS('bi fact_prediction_explanation'[shap_contribution]))", "0.0000"),
    ("Faux positifs", "CALCULATE(COUNTROWS('bi fact_credit_prediction'), 'bi fact_credit_prediction'[predicted_class] = 1, 'bi fact_credit_prediction'[observed_default] = 0)", "#,##0"),
    ("Faux negatifs", "CALCULATE(COUNTROWS('bi fact_credit_prediction'), 'bi fact_credit_prediction'[predicted_class] = 0, 'bi fact_credit_prediction'[observed_default] = 1)", "#,##0"),
    ("SHAP contribution positive", "CALCULATE(SUM('bi fact_prediction_explanation'[shap_contribution]), 'bi fact_prediction_explanation'[shap_contribution] > 0)", "0.0000"),
    ("SHAP contribution negative", "CALCULATE(SUM('bi fact_prediction_explanation'[shap_contribution]), 'bi fact_prediction_explanation'[shap_contribution] < 0)", "0.0000"),
    ("F2 comparaison selectionnee", f"SELECTEDVALUE('{MODEL_COMPARISON}'[f2_default])", "0.00%"),
    ("Seuil comparaison selectionne", f"SELECTEDVALUE('{MODEL_COMPARISON}'[threshold])", "0.000"),
]


def stable_id(value: str, length: int = 32) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, "smart-banking-analytics/" + value).hex[:length]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_visual_container_objects(visual: dict) -> bool:
    """Keep visual-container formatting under the PBIR ``visual`` node.

    Some template exports placed this property at the JSON root. Merge such
    legacy values into the nested location, with already-valid nested settings
    taking precedence on conflicts, and report whether the object changed.
    """
    root_objects = visual.pop("visualContainerObjects", None)
    visual_node = visual.setdefault("visual", {})
    nested_objects = visual_node.get("visualContainerObjects", {})
    if not isinstance(root_objects, dict) or not isinstance(nested_objects, dict):
        if root_objects is not None:
            visual["visualContainerObjects"] = root_objects
        return False
    if root_objects:
        def merge_preserving_nested(base: dict, override: dict) -> dict:
            merged = copy.deepcopy(base)
            for key, value in override.items():
                if isinstance(merged.get(key), dict) and isinstance(value, dict):
                    merged[key] = merge_preserving_nested(merged[key], value)
                elif isinstance(merged.get(key), list) and isinstance(value, list):
                    combined = copy.deepcopy(merged[key])
                    for index, item in enumerate(value):
                        if index < len(combined) and isinstance(combined[index], dict) and isinstance(item, dict):
                            combined[index] = merge_preserving_nested(combined[index], item)
                        elif index < len(combined):
                            combined[index] = copy.deepcopy(item)
                        else:
                            combined.append(copy.deepcopy(item))
                    merged[key] = combined
                else:
                    merged[key] = copy.deepcopy(value)
            return merged

        merged = merge_preserving_nested(root_objects, nested_objects)
        visual_node["visualContainerObjects"] = merged
        return True
    if nested_objects:
        visual_node["visualContainerObjects"] = nested_objects
    else:
        visual_node.pop("visualContainerObjects", None)
    return root_objects is not None


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def dax_string(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def tmdl_type(field: str) -> str:
    if field in {"model", "version", "method", "feature"}:
        return "string"
    if field.endswith("rows") or field in {"tn", "fp", "fn", "tp", "assessment_rows", "calibration_fit_rows"}:
        return "int64"
    return "double"


def tmdl_format(field: str) -> str | None:
    if field == "threshold":
        return "0.000"
    if field in {"mean_absolute_shap_probability"}:
        return "0.000000"
    if field in {
        "accuracy", "precision_default", "recall_default", "f1_default", "f2_default",
        "false_positive_rate", "false_negative_rate", "roc_auc", "pr_auc", "brier_score",
        "log_loss",
    }:
        return "0.0000"
    return "0" if tmdl_type(field) == "int64" else None


def dax_type(field: str) -> str:
    return "STRING" if tmdl_type(field) == "string" else ("INTEGER" if tmdl_type(field) == "int64" else "DOUBLE")


def write_calculated_table(name: str, file_stem: str, rows: list[dict[str, str]], fields: list[str]) -> None:
    lineage = stable_id("table/" + name)
    chunks = [f"table '{name}'", f"\tlineageTag: {lineage}", ""]
    for field in fields:
        chunks += [
            f"\tcolumn {field}",
            f"\t\tdataType: {tmdl_type(field)}",
            *([f"\t\tformatString: {tmdl_format(field)}"] if tmdl_format(field) else []),
            f"\t\tlineageTag: {stable_id(name + '/column/' + field)}",
            f"\t\tsummarizeBy: {'none' if tmdl_type(field) == 'string' else 'sum'}",
            # CalculatedTableColumn objects require a sourceColumn binding to
            # the identically named output column of the DATATABLE expression.
            f"\t\tsourceColumn: {field}",
            "",
        ]
    datatable = ["DATATABLE("]
    for field in fields:
        datatable.append(f"{dax_string(field)}, {dax_type(field)},")
    datatable.append("{")
    values = []
    for row in rows:
        cells = []
        for field in fields:
            value = row.get(field, "")
            if tmdl_type(field) == "string":
                cells.append(dax_string(value))
            elif tmdl_type(field) == "int64":
                cells.append(str(int(float(value or 0))))
            else:
                cells.append(format(float(value or 0), ".12g"))
        values.append("{ " + ", ".join(cells) + " }")
    for index, value in enumerate(values):
        datatable.append(value + ("," if index < len(values) - 1 else ""))
    datatable += ["}", ")"]
    chunks += [
        f"\tpartition '{name}' = calculated",
        "\t\tmode: import",
        "\t\tsource =",
        # TMDL uses tabs for structure. Prefix each physical DAX line (including
        # each DATATABLE row) identically so embedded DAX whitespace cannot be
        # mistaken for an invalid TMDL indentation level by Analysis Services.
        *["\t\t\t" + line for line in datatable],
        "",
        "\tannotation PBI_ResultType = Table",
        "",
    ]
    (TABLES_DIR / file_stem).write_text("\n".join(chunks), encoding="utf-8")


def set_column_format(table: str, column: str, format_string: str) -> None:
    path = TABLES_DIR / f"{table}.tmdl"
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(rf"\s+column\s+{re.escape(column)}\s*$", line)), None)
    if start is None:
        raise ValueError(f"Colonne TMDL introuvable: {table}.{column}")
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"\s+(?:column|measure|partition)\s+", lines[i])), len(lines))
    format_line = f"\t\tformatString: {format_string}"
    for index in range(start + 1, end):
        if lines[index].lstrip().startswith("formatString:"):
            lines[index] = format_line
            break
    else:
        data_type = next((i for i in range(start + 1, end) if lines[i].lstrip().startswith("dataType:")), None)
        if data_type is None:
            raise ValueError(f"Type TMDL absent pour: {table}.{column}")
        lines.insert(data_type + 1, format_line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def all_table_names_and_fields() -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    table_names: set[str] = set()
    columns: dict[str, set[str]] = {}
    measures: dict[str, set[str]] = {}
    for path in TABLES_DIR.glob("*.tmdl"):
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^table (.+)$", text, re.MULTILINE)
        if not match:
            continue
        table = match.group(1).strip().strip("'")
        table_names.add(table)
        columns[table] = set(re.findall(r"^\s+column (?:'([^']+)'|(\w+))", text, re.MULTILINE))
        columns[table] = {a or b for a, b in columns[table]}
        measures[table] = {a or b for a, b in re.findall(r"^\s+measure (?:'([^']+)'|(\w+))", text, re.MULTILINE)}
    return table_names, columns, measures


def add_semantic_model_objects() -> None:
    comparison = csv_rows(ROOT / "reports" / "week5" / "before_after_validation.csv")
    calibration = csv_rows(ROOT / "reports" / "week5" / "calibration_validation.csv")
    shap_rows = csv_rows(ROOT / "reports" / "week5" / "shap_global_importance.csv")
    write_calculated_table(
        MODEL_COMPARISON, "S6 Model Comparison Validation.tmdl", comparison,
        ["model", "version", "threshold", "accuracy", "precision_default", "recall_default",
         "f1_default", "f2_default", "false_positive_rate", "false_negative_rate", "roc_auc",
         "pr_auc", "brier_score", "log_loss", "tn", "fp", "fn", "tp"],
    )
    write_calculated_table(
        MODEL_CALIBRATION, "S6 Calibration Validation.tmdl", calibration,
        ["model", "method", "threshold", "accuracy", "precision_default", "recall_default",
         "f1_default", "f2_default", "false_positive_rate", "false_negative_rate", "roc_auc",
         "pr_auc", "brier_score", "log_loss", "tn", "fp", "fn", "tp",
         "calibration_fit_rows", "assessment_rows"],
    )
    write_calculated_table(
        SHAP_GLOBAL, "S6 SHAP Global.tmdl", shap_rows,
        ["feature", "mean_absolute_shap_probability"],
    )

    model_path = MODEL / "definition" / "model.tmdl"
    model_text = model_path.read_text(encoding="utf-8")
    for name in (MODEL_COMPARISON, MODEL_CALIBRATION, SHAP_GLOBAL):
        ref = f"ref table '{name}'"
        if ref not in model_text:
            model_text = model_text.replace("\nref cultureInfo", f"\n{ref}\n\nref cultureInfo")
    query_order_match = re.search(r"annotation PBI_QueryOrder = (\[[^\r\n]+\])", model_text)
    if query_order_match:
        order = json.loads(query_order_match.group(1))
        order.extend(name for name in (MODEL_COMPARISON, MODEL_CALIBRATION, SHAP_GLOBAL) if name not in order)
        model_text = model_text[:query_order_match.start(1)] + json.dumps(order, ensure_ascii=False) + model_text[query_order_match.end(1):]
    model_path.write_text(model_text, encoding="utf-8")

    client_path = TABLES_DIR / "bi dim_client.tmdl"
    client_text = client_path.read_text(encoding="utf-8")
    # The semantic model tables use the `bi ` prefix. Keep DAX row-count
    # expressions bound to the actual table names so measures do not resolve
    # to BLANK in Desktop.
    client_text = client_text.replace("COUNTROWS(fact_repayment)", "COUNTROWS('bi fact_repayment')")
    client_text = client_text.replace("COUNTROWS(fact_credit_prediction)", "COUNTROWS('bi fact_credit_prediction')")
    # Calculated columns have no sourceColumn binding; remove the property
    # from output produced by earlier versions of this generator.
    client_text = client_text.replace("\t\tsourceColumn: age_band\n", "")
    if "column age_band" not in client_text:
        calculated_column = f"""\tcolumn age_band =
\t\t\tSWITCH (
\t\t\t    TRUE(),
\t\t\t    'bi dim_client'[age] <= 25, \"<=25\",
\t\t\t    'bi dim_client'[age] <= 35, \"26-35\",
\t\t\t    'bi dim_client'[age] <= 45, \"36-45\",
\t\t\t    'bi dim_client'[age] <= 55, \"46-55\",
\t\t\t    \"56+\"
\t\t\t)
\t\tdataType: string
\t\tlineageTag: {stable_id('client/age_band')}
\t\tsummarizeBy: none

"""
        client_text = client_text.replace("\tpartition 'bi dim_client' = m", calculated_column + "\tpartition 'bi dim_client' = m")

    # Include the prepared measures exactly once; existing equivalents remain in place.
    _, _, measure_map = all_table_names_and_fields()
    existing_measures = measure_map.get(CLIENT, set())
    prepared_text = (DASHBOARD / "dax" / "measures.dax").read_text(encoding="utf-8")
    prepared: list[tuple[str, str]] = []
    for line in prepared_text.splitlines():
        line = line.strip()
        if not line or line.startswith("--") or "=" not in line:
            continue
        name, expression = line.split("=", 1)
        name, expression = name.strip(), expression.strip()
        if name in SKIP_EQUIVALENTS or name in existing_measures:
            continue
        for short, actual in {
            "dim_client[": "'bi dim_client'[",
            "fact_credit_application[": "'bi fact_credit_application'[",
            "fact_credit_prediction[": "'bi fact_credit_prediction'[",
            "fact_repayment[": "'bi fact_repayment'[",
            "fact_model_metrics[": "'bi fact_model_metrics'[",
            "dim_model[": "'bi dim_model'[",
        }.items():
            expression = expression.replace(short, actual)
        expression = expression.replace("[Demandes]", "[Nombre de demandes]")
        expression = expression.replace("[Clients]", "[Nombre de clients]")
        expression = expression.replace("[Dossiers evalues]", "[Dossiers évalués]")
        prepared.append((name, expression))

    existing = all_table_names_and_fields()[2].get(CLIENT, set())
    to_add: list[tuple[str, str, str | None]] = []
    for name, expr in prepared:
        if name not in existing:
            to_add.append((name, expr, None))
    for name, expr, fmt in EXTRA_MEASURES:
        if name not in existing:
            to_add.append((name, expr, fmt))

    lines = []
    for name, expr, fmt in to_add:
        lines.append(f"\tmeasure '{name}' = {expr}")
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines.append(f"\t\tlineageTag: {stable_id('measure/' + name)}")
        lines.append("")
    if lines:
        client_text = client_text.replace("\tpartition 'bi dim_client' = m", "\n".join(lines) + "\n\tpartition 'bi dim_client' = m")
    client_path.write_text(client_text, encoding="utf-8")

    # Preserve useful decimal precision in the human-readable tables.
    set_column_format(EXPLAIN, "shap_contribution", "0.000000")
    set_column_format(PRED, "probability_default", "0.00%")

    # A descriptive score bucket, not a lending decision band.
    prediction_path = TABLES_DIR / "bi fact_credit_prediction.tmdl"
    prediction_text = prediction_path.read_text(encoding="utf-8")
    prediction_text = prediction_text.replace("\t\tsourceColumn: probability_band\n", "")
    if "column probability_band" not in prediction_text:
        band = f"""\tcolumn probability_band =
\t\t\tSWITCH (
\t\t\t    TRUE(),
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.1, \"01 | 0-10%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.2, \"02 | 10-20%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.3, \"03 | 20-30%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.4, \"04 | 30-40%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.5, \"05 | 40-50%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.6, \"06 | 50-60%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.7, \"07 | 60-70%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.8, \"08 | 70-80%\",
\t\t\t    'bi fact_credit_prediction'[probability_default] < 0.9, \"09 | 80-90%\",
\t\t\t    \"10 | 90-100%\"
\t\t\t)
\t\tdataType: string
\t\tlineageTag: {stable_id('prediction/probability_band')}
\t\tsummarizeBy: none

"""
        prediction_text = prediction_text.replace("\tpartition 'bi fact_credit_prediction' = m", band + "\tpartition 'bi fact_credit_prediction' = m")
    prediction_path.write_text(prediction_text, encoding="utf-8")


def projection(entity: str, prop: str, kind: str = "Column", native: str | None = None) -> dict:
    expression = {"SourceRef": {"Entity": entity}}
    if kind == "Measure":
        field = {"Measure": {"Expression": expression, "Property": prop}}
    else:
        field = {"Column": {"Expression": expression, "Property": prop}}
    return {"field": field, "queryRef": f"{entity}.{prop}", "nativeQueryRef": native or FIELD_LABELS.get(prop, prop)}


FIELD_LABELS = {
    "model": "Modèle", "version": "Version", "method": "Calibration",
    "threshold": "Seuil", "accuracy": "Accuracy", "precision_default": "Précision défaut",
    "recall_default": "Recall défaut", "f1_default": "F1-score", "f2_default": "F2-score",
    "false_positive_rate": "Taux de faux positifs", "false_negative_rate": "Taux de faux négatifs",
    "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier_score": "Brier score",
    "log_loss": "Log loss", "tn": "Vrais négatifs (TN)", "fp": "Faux positifs (FP)",
    "fn": "Faux négatifs (FN)", "tp": "Vrais positifs (TP)",
    "feature": "Variable", "mean_absolute_shap_probability": "Importance SHAP moyenne absolue",
    "feature_name": "Variable", "feature_value": "Valeur de la variable",
    "shap_contribution": "Contribution SHAP", "contribution_direction": "Sens de contribution",
    "sk_id_curr": "Identifiant dossier", "application_date": "Date de demande",
    "credit_type": "Type de crédit", "observed_default": "Défaut observé",
    "probability_default": "Probabilité de défaut", "predicted_class": "Défaut prédit",
    "risk_level": "Niveau de risque", "context": "Partition", "employment_status": "Situation professionnelle",
    "income_source": "Source de revenu", "age_band": "Tranche d'âge", "monthly_income_mad": "Revenu mensuel (MAD)",
    "existing_debt_mad": "Dette existante (MAD)", "due_date": "Date d'échéance",
    "payment_date": "Date de paiement", "is_late_payment": "Paiement en retard",
    "is_partial_payment": "Paiement partiel", "payment_delay_days": "Retard (jours)",
    "amount_due_mad": "Montant dû (MAD)", "amount_paid_mad": "Montant payé (MAD)",
    "credit_status": "Statut du crédit", "credit_amount_mad": "Montant du crédit (MAD)",
    "credit_start_date": "Début du crédit", "overdue_days_max": "Retard maximal (jours)",
    "outstanding_balance_mad": "Solde restant dû (MAD)", "income_source": "Source de revenus",
    "Nombre de clients": "Clients", "Nombre de demandes": "Demandes",
    "Montant total des crédits": "Montant demandé total",
    "Montant moyen des crédits": "Montant moyen demandé",
    "Revenu mensuel moyen (MAD)": "Revenu moyen (MAD)",
    "Dossiers évalués": "Dossiers évalués", "Accuracy test finale": "Accuracy — test final",
    "Precision test finale": "Précision — test final", "Recall test final": "Recall — test final",
    "F1 test final": "F1 — test final", "F2 test final": "F2 — test final",
    "ROC AUC test final": "ROC-AUC — test final", "PR AUC test final": "PR-AUC — test final",
    "Brier test final": "Brier — test final",
}


def aggregation(entity: str, prop: str, function: int = 1) -> dict:
    col = {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}
    native_name = "Average" if function == 1 else "Sum"
    query_name = "Avg" if function == 1 else "Sum"
    return {
        "field": {"Aggregation": {"Expression": col, "Function": function}},
        "queryRef": f"{query_name}({entity}.{prop})",
        "nativeQueryRef": f"{native_name} of {prop}",
    }


def chart_value_projection(entity: str, prop: str) -> dict:
    """Return a valid Y projection: an existing measure or an explicit average."""
    path = TABLES_DIR / f"{entity}.tmdl"
    if not path.is_file():
        raise ValueError(f"Table TMDL inconnue pour la projection Y: {entity}")
    text = path.read_text(encoding="utf-8")
    declarations = []
    for line in text.splitlines():
        match = re.match(r"\s+(measure|column)\s+(?:'([^']+)'|(\w+))", line)
        if match:
            declarations.append((match.group(1), match.group(2) or match.group(3)))
    if ("measure", prop) in declarations:
        return projection(entity, prop, "Measure")
    if ("column", prop) in declarations:
        # TMDL columns in calculated DATATABLEs may inherit their types from
        # the partition expression instead of declaring dataType on the column.
        # Keep indentation matching line based: `\s` also consumes newlines.
        column = re.search(
            rf"(?ms)^[ \t]+column[ \t]+(?:'{re.escape(prop)}'|{re.escape(prop)})[ \t]*\n(?P<body>.*?)(?=^[ \t]+(?:column|measure|partition)[ \t]|\Z)",
            text,
        )
        data_type = re.search(r"(?m)^[ \t]+dataType:[ \t]*(\w+)", column.group("body")) if column else None
        type_name = data_type.group(1).lower() if data_type else None
        if type_name is None:
            # Read the declared DATATABLE schema, never infer numeric semantics
            # from a sample value. This remains valid when columns are inferred
            # as CalculatedTableColumn objects by Analysis Services.
            declared_type = re.search(
                rf'(?i)"{re.escape(prop)}"[ \t]*,[ \t]*(boolean|currency|datetime|double|integer|string)',
                text,
            )
            type_name = declared_type.group(1).lower() if declared_type else None
        if type_name in {"double", "int64", "integer", "decimal", "currency"}:
            return aggregation(entity, prop, function=1)
    raise ValueError(f"Champ Y non agrégable ou absent du modèle: {entity}.{prop}")


def date_hierarchy_projection(entity: str, prop: str, level: str, active: bool) -> dict:
    template_line = TEMPLATES["lineChart"]["visual"]["query"]["queryState"]["Category"]["projections"][0]
    item = copy.deepcopy(template_line)
    source = item["field"]["HierarchyLevel"]["Expression"]["Hierarchy"]["Expression"]["PropertyVariationSource"]
    source["Expression"]["SourceRef"]["Entity"] = entity
    source["Property"] = prop
    item["field"]["HierarchyLevel"]["Level"] = level
    item["queryRef"] = f"{entity}.{prop}.Variation.Hiérarchie de dates.{level}"
    item["nativeQueryRef"] = f"{prop} {level}"
    item["active"] = active
    return item


def new_visual(page_id: str, index: int, visual_type: str, position: tuple[float, float, float, float], query_state: dict | None = None) -> dict:
    template_type = visual_type if visual_type in TEMPLATES else "clusteredBarChart"
    visual = copy.deepcopy(TEMPLATES[template_type])
    visual_id = stable_id(f"visual/{page_id}/{index}", 20)
    visual["name"] = visual_id
    x, y, width, height = position
    visual["position"] = {"x": x, "y": y, "z": index * 1000, "height": height, "width": width, "tabOrder": index * 1000}
    if visual_type == "textbox":
        paragraphs = visual["visual"]["objects"]["general"][0]["properties"]["paragraphs"]
        paragraphs[0]["textRuns"][0]["value"] = "SMART BANKING ANALYTICS"
        paragraphs[2]["textRuns"][0]["value"] = page_id.replace("-", " ").title()
        if not any("synthétiques" in "".join(run.get("value", "") for run in p.get("textRuns", [])) for p in paragraphs):
            paragraphs.append({"textRuns": [{"value": "Données synthétiques — outil expérimental d’aide à la décision humaine"}]})
        visual["visual"].pop("query", None)
    else:
        visual["visual"]["visualType"] = visual_type
        if query_state is not None:
            visual["visual"]["query"] = {"queryState": query_state}
        if visual_type == "tableEx":
            visual["visual"]["objects"] = {
                "columnHeaders": [{"properties": {
                    "columnAdjustment": {"expr": {"Literal": {"Value": "'growToFit'"}}},
                    "autoSizeColumnWidth": {"expr": {"Literal": {"Value": "true"}}},
                }}]
            }
            visual["visual"]["visualContainerObjects"] = {
                "stylePreset": [{"properties": {"name": {"expr": {"Literal": {"Value": "'AlternatingRows'"}}}}}]
            }
        elif visual_type == "slicer":
            visual["visual"]["objects"] = {
                "data": [{"properties": {"mode": {"expr": {"Literal": {"Value": "'Basic'"}}}}}],
                "general": [{"properties": {}}],
            }
    return visual


def make_chart(page_id: str, index: int, chart_type: str, pos: tuple[float, float, float, float], category: tuple[str, str] | list[tuple[str, str]], measure: tuple[str, str], series: tuple[str, str] | None = None) -> dict:
    categories = category if isinstance(category, list) else [category]
    state = {"Category": {"projections": [projection(t, c) for t, c in categories]},
             "Y": {"projections": [chart_value_projection(measure[0], measure[1])]}}
    if series:
        state["Series"] = {"projections": [projection(series[0], series[1])]}
    if chart_type == "lineChart":
        date_ref = categories[0]
        state["Category"]["projections"] = [
            date_hierarchy_projection(date_ref[0], date_ref[1], "Année", True),
            date_hierarchy_projection(date_ref[0], date_ref[1], "Mois", True),
        ]
    return new_visual(page_id, index, chart_type, pos, state)


def make_card(page_id: str, index: int, pos: tuple[float, float, float, float], measures: list[tuple[str, str]]) -> dict:
    projections = []
    for item in measures:
        entity, measure = item[:2]
        label = item[2] if len(item) > 2 else None
        projections.append(projection(entity, measure, "Measure", native=label))
    return new_visual(page_id, index, "cardVisual", pos, {"Data": {"projections": projections}})


def make_slicer(page_id: str, index: int, pos: tuple[float, float, float, float], entity: str, prop: str, date: bool = False) -> dict:
    vis = new_visual(page_id, index, "slicer", pos, {"Values": {"projections": [projection(entity, prop)]}})
    if date:
        vis["visual"]["objects"]["data"][0]["properties"]["mode"]["expr"]["Literal"]["Value"] = "'Between'"
    return vis


def make_table(page_id: str, index: int, pos: tuple[float, float, float, float], fields: list[tuple[str, str, str]]) -> dict:
    return new_visual(page_id, index, "tableEx", pos, {"Values": {"projections": [projection(t, p, k) for t, p, k in fields]}})


def make_scatter(page_id: str, index: int, pos: tuple[float, float, float, float], category: tuple[str, str], x: tuple[str, str], y: tuple[str, str]) -> dict:
    state = {
        "Category": {"projections": [projection(category[0], category[1])]},
        "X": {"projections": [aggregation(x[0], x[1])]},
        "Y": {"projections": [aggregation(y[0], y[1])]},
    }
    return new_visual(page_id, index, "scatterChart", pos, state)


def textbox_for_existing(visual: dict, disclaimer: bool = False) -> dict:
    paragraphs = visual["visual"]["objects"]["general"][0]["properties"]["paragraphs"]
    if disclaimer and not any("synthétiques" in "".join(run.get("value", "") for run in p.get("textRuns", [])) for p in paragraphs):
        paragraphs.append({"textRuns": [{"value": "Données synthétiques — outil expérimental d’aide à la décision humaine"}]})
        visual["position"]["width"] = 1900
        visual["position"]["height"] = max(visual["position"].get("height", 0), 125)
    text_runs = [run for paragraph in paragraphs for run in paragraph.get("textRuns", [])]
    if text_runs:
        text_runs[0].setdefault("textStyle", {}).update({
            "fontFamily": "Aptos Display", "fontSize": "28px", "color": "#12304A", "fontWeight": "bold",
        })
    if len(paragraphs) > 2 and paragraphs[2].get("textRuns"):
        paragraphs[2]["textRuns"][0].setdefault("textStyle", {}).update({
            "fontFamily": "Aptos", "fontSize": "20px", "color": "#2E77A5", "fontWeight": "bold",
        })
    if len(paragraphs) > 3 and paragraphs[3].get("textRuns"):
        paragraphs[3]["textRuns"][0].setdefault("textStyle", {}).update({
            "fontFamily": "Aptos", "fontSize": "11px", "color": "#5B6B7A",
        })
    return visual


def set_visual_title(visual: dict, title: str) -> None:
    container = visual["visual"].setdefault("visualContainerObjects", {})
    item = {"properties": {
        "show": {"expr": {"Literal": {"Value": "true"}}},
        "text": {"expr": {"Literal": {"Value": "'" + title.replace("'", "''") + "'"}}},
    }}
    container["title"] = [item]


def apply_professional_layout() -> None:
    """Apply the shared 16:9 layout and visible French titles to all report pages."""
    metadata = read_json(PAGES_DIR / "pages.json")
    layouts = {
        "7c94e8da7e9e4652c4a1": {
            "8e30ed6ea4bd163a8667": (30, 132, 1860, 128),
            "cc11153330425a48efe5": (333, 275, 608, 72),
            "db4cefc2cd3d04ec0bd8": (979, 275, 608, 72),
            "9b8b040086db451ae3a5": (30, 370, 915, 300),
            "3f567f37d3bec479b41e": (975, 370, 915, 300),
            "29052aa8da6f7085b09a": (30, 695, 915, 335),
            "54d80eb105166c33f8a3": (975, 695, 915, 335),
            "fa2774a4ed91d9cec9dd": (30, 15, 1860, 102),
        },
        stable_id("page/s6-clients", 20): {
            "5fe647eed61e5013b7ce": (30, 132, 1860, 120),
            "f1f760c89548578f8371": (30, 272, 608, 72),
            "af756b9c900f59a0823a": (656, 272, 608, 72),
            "f3440b7df898586e8350": (1282, 272, 608, 72),
            "610cd281cbfa509abe1e": (30, 370, 608, 280),
            "6dcd33b476a256cdb901": (656, 370, 608, 280),
            "7b546c8ab8875fdb9ac2": (1282, 370, 608, 280),
            "7b19d69f01d75b6787fd": (30, 675, 915, 355),
            "b23a790f48c55de29e3a": (975, 675, 915, 355),
            "74a57497b50c5ca8a8a3": (30, 15, 1860, 102),
        },
        stable_id("page/s6-risque", 20): {
            "211e8de8ec515f9fa723": (30, 132, 1860, 120),
            "cc5bf5c7106457fb8f1a": (30, 272, 608, 72),
            "f262b3a34bb357ecb2d9": (656, 272, 608, 72),
            "e51eeb3664ea52f1af03": (1282, 272, 608, 72),
            "ae2e2f96f1a15bcb8788": (30, 370, 608, 230),
            "d00be0ae43cb5100bebf": (656, 370, 608, 230),
            "36bda30d6db752e7a1ef": (1282, 370, 608, 230),
            "1caf3a28ab0a517d8b2b": (30, 620, 915, 220),
            "080d728701ac5d0a9b83": (975, 620, 915, 220),
            "d57c1c7fc96356558a1c": (30, 855, 1860, 190),
            "e402a4b040805778bfcd": (30, 15, 1860, 102),
        },
        stable_id("page/s6-performance-ml", 20): {
            "74b30abd459e57d3b526": (30, 132, 1860, 112),
            "b538d0ea6f065cddbe99": (30, 262, 915, 72),
            "05198ba553915b3eaf8f": (975, 262, 915, 72),
            "25da111ed7765efeba56": (30, 355, 915, 260),
            "bc4c1d85243e5f4eadac": (975, 355, 915, 260),
            "30cc0760a33055b3a395": (30, 635, 1860, 400),
            "d566e799d83e5a619c49": (30, 15, 1860, 102),
        },
        stable_id("page/s6-shap", 20): {
            "fe16334f3ba157299a64": (30, 132, 1860, 112),
            "e2b741383c085e03a5a2": (30, 262, 608, 72),
            "7127fc3926545f4495e0": (656, 262, 608, 72),
            "2de110830d6757548eaf": (1282, 262, 608, 72),
            "d0808b43dd0e52de8c2e": (30, 355, 915, 280),
            "1b9f8a29e5595939aebb": (975, 355, 915, 280),
            "8055a91c03af5a7593cb": (30, 655, 1860, 380),
            "94163c177a34596fbb26": (30, 15, 1860, 102),
        },
        stable_id("page/s6-remboursements", 20): {
            "a9b7ffdeb9d656ef80fc": (30, 132, 1860, 112),
            "ea55e3e19095530bb7bc": (30, 262, 915, 72),
            "da06107c5ae75414b110": (975, 262, 915, 72),
            "e256e56db0d85b62a027": (30, 355, 608, 270),
            "b3a9cdeb84ff546ca60f": (656, 355, 608, 270),
            "d253035e19025295968e": (1282, 355, 608, 270),
            "3a18da30228d5d1b80f5": (30, 645, 915, 390),
            "3d709d2ab6a15d74a62a": (975, 645, 915, 390),
            "c55854e9fd9b5edda690": (30, 15, 1860, 102),
        },
    }
    titles = {
        "29052aa8da6f7085b09a": "Répartition des remboursements observés",
        "3f567f37d3bec479b41e": "Demandes par type de crédit",
        "54d80eb105166c33f8a3": "Montants demandés par type de crédit",
        "9b8b040086db451ae3a5": "Évolution mensuelle des demandes",
        "610cd281cbfa509abe1e": "Clients par tranche d'âge",
        "6dcd33b476a256cdb901": "Clients par situation professionnelle",
        "7b546c8ab8875fdb9ac2": "Répartition des sources de revenus",
        "7b19d69f01d75b6787fd": "Revenu moyen par source de revenus",
        "b23a790f48c55de29e3a": "Relation entre revenus et dettes",
        "ae2e2f96f1a15bcb8788": "Probabilité moyenne par type de crédit",
        "d00be0ae43cb5100bebf": "Dossiers par niveau de risque prédit",
        "36bda30d6db752e7a1ef": "Dossiers par tranche de probabilité",
        "1caf3a28ab0a517d8b2b": "Probabilité moyenne de défaut dans le temps",
        "080d728701ac5d0a9b83": "Revenus et dettes des dossiers évalués",
        "d57c1c7fc96356558a1c": "Détail des demandes évaluées — défaut observé et prédit",
        "25da111ed7765efeba56": "F2-score — référence et modèles optimisés (validation)",
        "bc4c1d85243e5f4eadac": "Brier score — validation de la calibration",
        "30cc0760a33055b3a395": "Métriques de validation et matrice de confusion",
        "d0808b43dd0e52de8c2e": "Importance globale des variables — SHAP",
        "1b9f8a29e5595939aebb": "Contributions SHAP positives et négatives",
        "8055a91c03af5a7593cb": "Explications SHAP individuelles réellement enregistrées",
        "e256e56db0d85b62a027": "Évolution mensuelle des remboursements",
        "b3a9cdeb84ff546ca60f": "Paiements en retard par échéance",
        "d253035e19025295968e": "Répartition des paiements partiels",
        "3a18da30228d5d1b80f5": "Détail des remboursements",
        "3d709d2ab6a15d74a62a": "Historique des crédits",
    }
    headings = {
        "7c94e8da7e9e4652c4a1": "Vue globale du portefeuille bancaire",
        stable_id("page/s6-clients", 20): "Analyse descriptive des clients",
        stable_id("page/s6-risque", 20): "Analyse du risque de crédit",
        stable_id("page/s6-performance-ml", 20): "Performance ML — validation comparative et test final",
        stable_id("page/s6-shap", 20): "Explainable AI — facteurs associés au risque",
        stable_id("page/s6-remboursements", 20): "Analyse des remboursements",
    }
    for page_id in metadata.get("pageOrder", []):
        page_dir = PAGES_DIR / page_id
        page_visuals = list((page_dir / "visuals").glob("*/visual.json"))
        page_layout = layouts.get(page_id, {})
        for path in page_visuals:
            obj = read_json(path)
            visual_id = obj.get("name", path.parent.name)
            if visual_id in page_layout:
                x, y, width, height = page_layout[visual_id]
                obj["position"].update({"x": x, "y": y, "width": width, "height": height})
            if obj.get("visual", {}).get("visualType") == "textbox":
                textbox_for_existing(obj, disclaimer=True)
                paragraphs = obj["visual"]["objects"]["general"][0]["properties"]["paragraphs"]
                if len(paragraphs) > 2 and paragraphs[2].get("textRuns"):
                    paragraphs[2]["textRuns"][0]["value"] = headings.get(page_id, paragraphs[2]["textRuns"][0]["value"])
            if visual_id in titles:
                set_visual_title(obj, titles[visual_id])
            # Store readable labels while preserving the semantic entity/property.
            for role in obj.get("visual", {}).get("query", {}).get("queryState", {}).values():
                for item in role.get("projections", []):
                    item["nativeQueryRef"] = FIELD_LABELS.get(item.get("nativeQueryRef", ""), item.get("nativeQueryRef", ""))
            normalize_visual_container_objects(obj)
            write_json(path, obj)


def add_page(display_name: str, slug: str, builders: list) -> None:
    page_id = stable_id("page/" + slug, 20)
    page_path = PAGES_DIR / page_id
    page_path.mkdir(parents=True, exist_ok=True)
    base_page = read_json(PAGES_DIR / "7c94e8da7e9e4652c4a1" / "page.json")
    base_page["name"] = page_id
    base_page["displayName"] = display_name
    if "pageBinding" in base_page:
        base_page["pageBinding"]["name"] = stable_id("binding/" + slug, 20)
    write_json(page_path / "page.json", base_page)
    visuals_dir = page_path / "visuals"
    visuals_dir.mkdir(exist_ok=True)
    title = new_visual(page_id, 1, "textbox", (30, 10, 1860, 68))
    title["visual"]["objects"]["general"][0]["properties"]["paragraphs"][2]["textRuns"][0]["value"] = display_name
    visuals = [title] + [builder(page_id, i + 2) for i, builder in enumerate(builders)]
    for visual in visuals:
        write_json(visuals_dir / visual["name"] / "visual.json", visual)


def grid_row(count: int, y: float, height: float, margin: float = 30, gap: float = 20) -> list[tuple[float, float, float, float]]:
    width = (1920 - 2 * margin - gap * (count - 1)) / count
    return [(margin + i * (width + gap), y, width, height) for i in range(count)]


def ensure_pages_and_visuals() -> None:
    global TEMPLATES
    existing_dir = PAGES_DIR / "7c94e8da7e9e4652c4a1" / "visuals"
    TEMPLATES = {}
    for path in existing_dir.glob("*/visual.json"):
        obj = read_json(path)
        TEMPLATES[obj["visual"]["visualType"]] = obj

    # Improve the original page in place: retain its visuals and filters, add the existing clients KPI.
    original_visuals = existing_dir
    card_path = original_visuals / "8e30ed6ea4bd163a8667" / "visual.json"
    card = read_json(card_path)
    data_proj = card["visual"]["query"]["queryState"]["Data"]["projections"]
    client_query_ref = f"{CLIENT}.Nombre de clients"
    if not any(p.get("queryRef") == client_query_ref for p in data_proj):
        data_proj.insert(0, projection(CLIENT, "Nombre de clients", "Measure"))
    # Preserve the manually authored layout exactly; widening this card overlaps
    # the neighbouring donut visual in the saved first page.
    backup_card = BACKUP / "Smart_Banking_Analytics.Report" / "definition" / "pages" / "7c94e8da7e9e4652c4a1" / "visuals" / "8e30ed6ea4bd163a8667" / "visual.json"
    if backup_card.is_file():
        card["position"] = read_json(backup_card)["position"]
    write_json(card_path, card)
    text_path = original_visuals / "fa2774a4ed91d9cec9dd" / "visual.json"
    write_json(text_path, textbox_for_existing(read_json(text_path), disclaimer=True))

    # Page 2: descriptive customer profiling. Demographic charts are audit-only.
    p = "s6-clients"
    positions4 = grid_row(4, 84, 104, 30, 12)
    positions3s = grid_row(3, 205, 78, 30, 18)
    top3 = grid_row(3, 306, 325)
    bottom2 = grid_row(2, 656, 365)
    builders = [
        lambda pid, i: make_card(pid, i, positions4[0], [(CLIENT, "Nombre de clients"), (CLIENT, "Revenu mensuel moyen (MAD)"), (CLIENT, "Dette moyenne (MAD)"), (CLIENT, "Épargne moyenne (MAD)")]),
        lambda pid, i: make_slicer(pid, i, positions3s[0], CLIENT, "employment_status"),
        lambda pid, i: make_slicer(pid, i, positions3s[1], PROFILE, "income_source"),
        lambda pid, i: make_slicer(pid, i, positions3s[2], PROFILE, "application_date", date=True),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", top3[0], (CLIENT, "age_band"), (CLIENT, "Nombre de clients")),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", top3[1], (CLIENT, "employment_status"), (CLIENT, "Nombre de clients")),
        lambda pid, i: make_chart(pid, i, "donutChart", top3[2], (PROFILE, "income_source"), (CLIENT, "Nombre de clients")),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", bottom2[0], (PROFILE, "income_source"), (CLIENT, "Revenu mensuel moyen (MAD)")),
        lambda pid, i: make_scatter(pid, i, bottom2[1], (CLIENT, "sk_id_curr"), (PROFILE, "monthly_income_mad"), (PROFILE, "existing_debt_mad")),
    ]
    add_page("02 - Analyse des clients", p, builders)

    # Page 3: observed outcomes and model estimates remain distinct fields and visuals.
    p = "s6-risque"
    positions4 = grid_row(4, 84, 104, 30, 12)
    positions3s = grid_row(3, 205, 78, 30, 18)
    top3 = grid_row(3, 306, 260)
    middle2 = grid_row(2, 585, 260)
    bottom = (30, 865, 1860, 185)
    builders = [
        lambda pid, i: make_card(pid, i, positions4[0], [(CLIENT, "Taux de defaut observe portefeuille"), (CLIENT, "Taux de defaut predit"), (CLIENT, "Dossiers évalués"), (CLIENT, "Couverture predictions")]),
        lambda pid, i: make_slicer(pid, i, positions3s[0], PRED, "context"),
        lambda pid, i: make_slicer(pid, i, positions3s[1], PRED, "risk_level"),
        lambda pid, i: make_slicer(pid, i, positions3s[2], PRED, "credit_type"),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", top3[0], (PRED, "probability_band"), (CLIENT, "Dossiers évalués")),
        lambda pid, i: make_chart(pid, i, "donutChart", top3[1], (PRED, "risk_level"), (CLIENT, "Dossiers évalués")),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", top3[2], (PRED, "credit_type"), (CLIENT, "Probabilite moyenne de defaut")),
        lambda pid, i: make_chart(pid, i, "lineChart", middle2[0], (PRED, "application_date"), (CLIENT, "Probabilite moyenne de defaut")),
        lambda pid, i: make_scatter(pid, i, middle2[1], (PRED, "sk_id_curr"), (PROFILE, "monthly_income_mad"), (PROFILE, "existing_debt_mad")),
        lambda pid, i: make_table(pid, i, bottom, [(PRED,"sk_id_curr","Column"),(PRED,"application_date","Column"),(PRED,"credit_type","Column"),(PRED,"observed_default","Column"),(PRED,"probability_default","Column"),(PRED,"predicted_class","Column"),(PRED,"context","Column"),(PRED,"risk_level","Column")]),
    ]
    add_page("03 - Risque de crédit", p, builders)

    # Page 4: three-algorithm S4/S5 validation comparison comes from the exact week-5 CSV.
    p = "s6-performance-ml"
    positions5 = grid_row(5, 84, 100, 25, 12)
    positions2s = grid_row(2, 195, 78, 30, 24)
    charts = grid_row(2, 296, 300)
    bottom = (30, 620, 1860, 410)
    builders = [
        lambda pid, i: make_card(pid, i, positions5[0], [
            (CLIENT, "Accuracy test finale", "Accuracy"),
            (CLIENT, "Precision test finale", "Précision défaut"),
            (CLIENT, "Recall test final", "Recall défaut"),
            (CLIENT, "F1 test final", "F1-score"),
            (CLIENT, "F2 test final", "F2-score"),
            (CLIENT, "ROC AUC test final", "ROC-AUC"),
            (CLIENT, "PR AUC test final", "PR-AUC"),
            (CLIENT, "Brier test final", "Brier score"),
        ]),
        lambda pid, i: make_slicer(pid, i, positions2s[0], MODEL_COMPARISON, "model"),
        lambda pid, i: make_slicer(pid, i, positions2s[1], MODEL_COMPARISON, "version"),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", charts[0], (MODEL_COMPARISON,"model"), (MODEL_COMPARISON,"f2_default"), (MODEL_COMPARISON,"version")),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", charts[1], (MODEL_CALIBRATION,"method"), (MODEL_CALIBRATION,"brier_score"), (MODEL_CALIBRATION,"model")),
        lambda pid, i: make_table(pid, i, bottom, [(MODEL_COMPARISON,"model","Column"),(MODEL_COMPARISON,"version","Column"),(MODEL_COMPARISON,"accuracy","Column"),(MODEL_COMPARISON,"precision_default","Column"),(MODEL_COMPARISON,"recall_default","Column"),(MODEL_COMPARISON,"f1_default","Column"),(MODEL_COMPARISON,"f2_default","Column"),(MODEL_COMPARISON,"roc_auc","Column"),(MODEL_COMPARISON,"pr_auc","Column"),(MODEL_COMPARISON,"brier_score","Column"),(MODEL_COMPARISON,"tn","Column"),(MODEL_COMPARISON,"fp","Column"),(MODEL_COMPARISON,"fn","Column"),(MODEL_COMPARISON,"tp","Column")]),
    ]
    add_page("04 - Performance Machine Learning", p, builders)

    # Page 5: global and local SHAP views use only recorded artifacts (160 global sample, 60 local rows).
    p = "s6-shap"
    positions2c = grid_row(2, 84, 100, 30, 24)
    positions3s = grid_row(3, 195, 78, 30, 18)
    top2 = grid_row(2, 296, 300)
    bottom = (30, 620, 1860, 410)
    builders = [
        lambda pid, i: make_card(pid, i, positions2c[0], [(CLIENT,"SHAP moyen absolu"),(CLIENT,"Faux positifs"),(CLIENT,"Faux negatifs")]),
        lambda pid, i: make_slicer(pid, i, positions3s[0], EXPLAIN, "sk_id_curr"),
        lambda pid, i: make_slicer(pid, i, positions3s[1], EXPLAIN, "context"),
        lambda pid, i: make_slicer(pid, i, positions3s[2], EXPLAIN, "feature_name"),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", top2[0], (SHAP_GLOBAL,"feature"), (SHAP_GLOBAL,"mean_absolute_shap_probability")),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", top2[1], (EXPLAIN,"feature_name"), (EXPLAIN,"shap_contribution"), (EXPLAIN,"contribution_direction")),
        lambda pid, i: make_table(pid, i, bottom, [(EXPLAIN,"sk_id_curr","Column"),(EXPLAIN,"prediction_id","Column"),(EXPLAIN,"context","Column"),(EXPLAIN,"probability_default","Column"),(EXPLAIN,"predicted_class","Column"),(EXPLAIN,"risk_level","Column"),(EXPLAIN,"feature_name","Column"),(EXPLAIN,"feature_value","Column"),(EXPLAIN,"shap_contribution","Column"),(EXPLAIN,"contribution_direction","Column")]),
    ]
    add_page("05 - Explainable AI SHAP", p, builders)

    # Page 6: post-decision repayment facts remain separate from prediction-time variables.
    p = "s6-remboursements"
    positions5 = grid_row(5, 84, 100, 25, 12)
    positions2s = grid_row(2, 195, 78, 30, 24)
    charts = grid_row(3, 296, 290)
    tables = grid_row(2, 610, 420)
    builders = [
        lambda pid, i: make_card(pid, i, positions5[0], [(CLIENT,"Remboursements"),(CLIENT,"Montant rembourse (MAD)"),(CLIENT,"Paiements en retard"),(CLIENT,"Taux de retard"),(CLIENT,"Paiements partiels")]),
        lambda pid, i: make_slicer(pid, i, positions2s[0], PAYMENT, "due_date", date=True),
        lambda pid, i: make_slicer(pid, i, positions2s[1], HISTORY, "credit_status"),
        lambda pid, i: make_chart(pid, i, "lineChart", charts[0], (PAYMENT,"due_date"), (CLIENT,"Remboursements")),
        lambda pid, i: make_chart(pid, i, "clusteredBarChart", charts[1], (PAYMENT,"due_date"), (CLIENT,"Paiements en retard")),
        lambda pid, i: make_chart(pid, i, "donutChart", charts[2], (PAYMENT,"is_partial_payment"), (CLIENT,"Remboursements")),
        lambda pid, i: make_table(pid, i, tables[0], [(PAYMENT,"sk_id_curr","Column"),(PAYMENT,"instalment_number","Column"),(PAYMENT,"due_date","Column"),(PAYMENT,"payment_date","Column"),(PAYMENT,"amount_due_mad","Column"),(PAYMENT,"amount_paid_mad","Column"),(PAYMENT,"payment_delay_days","Column"),(PAYMENT,"is_late_payment","Column"),(PAYMENT,"is_partial_payment","Column")]),
        lambda pid, i: make_table(pid, i, tables[1], [(HISTORY,"sk_id_curr","Column"),(HISTORY,"credit_type","Column"),(HISTORY,"credit_amount_mad","Column"),(HISTORY,"credit_start_date","Column"),(HISTORY,"credit_status","Column"),(HISTORY,"overdue_days_max","Column"),(HISTORY,"outstanding_balance_mad","Column")]),
    ]
    add_page("06 - Analyse des remboursements", p, builders)

    pages_metadata_path = PAGES_DIR / "pages.json"
    metadata = read_json(pages_metadata_path)
    order = metadata.get("pageOrder", [])
    for slug in ("s6-clients", "s6-risque", "s6-performance-ml", "s6-shap", "s6-remboursements"):
        page_id = stable_id("page/" + slug, 20)
        if page_id not in order:
            order.append(page_id)
    metadata["pageOrder"] = order
    metadata["activePageName"] = "7c94e8da7e9e4652c4a1"
    write_json(pages_metadata_path, metadata)

    # Normalize all existing and generated visuals, including visuals copied
    # from the original Desktop-authored page.
    for path in PAGES_DIR.glob("*/visuals/*/visual.json"):
        obj = read_json(path)
        if normalize_visual_container_objects(obj):
            write_json(path, obj)


def main() -> None:
    if not (PROJECT / "Smart_Banking_Analytics.pbip").is_file():
        raise SystemExit("Projet PBIP absent; aucun fichier n'a été modifié.")
    if not (MODEL / "definition" / "model.tmdl").is_file() or not (DEFINITION / "pages" / "pages.json").is_file():
        raise SystemExit("Définitions TMDL/PBIR incomplètes; aucun fichier n'a été modifié.")
    if not BACKUP.is_dir():
        raise SystemExit("La sauvegarde préalable du projet est absente; aucun fichier n'a été modifié.")
    add_semantic_model_objects()
    ensure_pages_and_visuals()
    apply_professional_layout()
    print(json.dumps({"project": str(PROJECT), "pages": 6, "preserved_page": "01 - Vue globale bancaire",
                      "generated_pages": ["02 - Analyse des clients", "03 - Risque de crédit",
                                          "04 - Performance Machine Learning", "05 - Explainable AI SHAP",
                                          "06 - Analyse des remboursements"],
                      "comparison_rows": len(csv_rows(ROOT / "reports" / "week5" / "before_after_validation.csv")),
                      "calibration_rows": len(csv_rows(ROOT / "reports" / "week5" / "calibration_validation.csv")),
                      "shap_global_rows": len(csv_rows(ROOT / "reports" / "week5" / "shap_global_importance.csv"))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
