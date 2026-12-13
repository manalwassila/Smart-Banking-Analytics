"""Read-only quality, relationship, class-balance, and leakage audit of CSV data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
TABLES = {
    "clients": {"pk": "SK_ID_CURR", "fk": None},
    "financial_profiles": {"pk": "SK_ID_CURR", "fk": "SK_ID_CURR"},
    "credit_applications": {"pk": "SK_ID_CURR", "fk": "SK_ID_CURR"},
    "credit_history": {"pk": "SK_ID_BUREAU", "fk": "SK_ID_CURR"},
    "repayments": {"pk": "SK_ID_INSTALMENT", "fk": "SK_ID_CURR"},
    "bureau_monthly": {"pk": "SK_ID_MONTH", "fk": "SK_ID_CURR"},
    "assets": {"pk": "SK_ID_CURR", "fk": "SK_ID_CURR"},
    "insurance": {"pk": "SK_ID_CURR", "fk": "SK_ID_CURR"},
    "decision_scenarios": {"pk": "SK_ID_CURR", "fk": "SK_ID_CURR"},
}
FORBIDDEN_AT_INTAKE = [
    "TARGET", "TARGET_LABEL", "INTEREST_RATE_ANNUAL_PCT",
    "ESTIMATED_MONTHLY_INSTALLMENT_MAD", "CREDIT_TO_ANNUAL_INCOME",
    "PAYMENT_TO_INCOME_RATIO", "DEBT_TO_INCOME_RATIO",
    "DEMO_RISK_SCORE", "DEMO_RISK_LEVEL", "MAX_AFFORDABLE_MONTHLY_INSTALLMENT_MAD",
    "MAX_AFFORDABLE_LOAN_AMOUNT_MAD", "RECOMMENDED_DECISION",
    "RECOMMENDED_FINANCING_RATIO", "RECOMMENDED_LOAN_AMOUNT_MAD",
    "PROPOSED_ANNUAL_INTEREST_RATE_PCT", "ESTIMATED_NEW_MONTHLY_INSTALLMENT_MAD",
    "HUMAN_VALIDATION_STATUS", "POLICY_SCENARIO_VERSION",
]


def _outliers(frame: pd.DataFrame) -> list[dict[str, Any]]:
    results = []
    for column in frame.select_dtypes(include="number").columns:
        if column.startswith("SK_ID_") or column in {"TARGET"} or column.startswith(("HAS_", "IS_", "OWNS_")):
            continue
        values = frame[column].replace([np.inf, -np.inf], np.nan).dropna()
        if values.nunique() < 5:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        results.append({
            "variable": column,
            "q1": float(q1), "q3": float(q3), "iqr_lower": float(lower), "iqr_upper": float(upper),
            "outlier_count": count, "outlier_rate": float(count / max(len(values), 1)),
            "treatment": "signalement uniquement; aucune suppression/cap automatique",
        })
    return sorted(results, key=lambda item: item["outlier_rate"], reverse=True)


def audit(raw_dir: Path = RAW, reports_dir: Path = REPORTS) -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    table_quality = []
    for table, keys in TABLES.items():
        path = raw_dir / f"{table}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Table requise absente : {path}")
        frame = pd.read_csv(path, low_memory=False)
        missing_key = set([keys["pk"]] + ([keys["fk"]] if keys["fk"] else [])).difference(frame.columns)
        if missing_key:
            raise ValueError(f"Clé(s) absente(s) dans {table}: {sorted(missing_key)}")
        frames[table] = frame
        table_quality.append({
            "table": table,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "missing_cells": int(frame.isna().sum().sum()),
            "missing_rate": float(frame.isna().mean().mean()),
            "duplicate_rows": int(frame.duplicated().sum()),
            "primary_key_nulls": int(frame[keys["pk"]].isna().sum()),
            "primary_key_duplicate_rows": int(frame[keys["pk"]].duplicated().sum()),
            "columns": frame.columns.tolist(),
        })

    client_ids = set(frames["clients"]["SK_ID_CURR"])
    relationships = []
    for table, keys in TABLES.items():
        foreign_key = keys["fk"]
        if not foreign_key:
            continue
        orphan_count = int((~frames[table][foreign_key].isin(client_ids)).sum())
        relationships.append({
            "table": table, "column": foreign_key, "references": "clients.SK_ID_CURR",
            "orphan_rows": orphan_count, "valid": orphan_count == 0,
        })

    applications = frames["credit_applications"]
    if "TARGET" not in applications:
        raise ValueError("TARGET absent de credit_applications.csv")
    target = pd.to_numeric(applications["TARGET"], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("TARGET contient des valeurs absentes ou non binaires")
    target_counts = target.value_counts().reindex([0, 1], fill_value=0)
    target_dist = {str(label): {"count": int(target_counts.loc[label]), "rate": float(target.eq(label).mean())}
                   for label in [0, 1]}

    profiles = frames["financial_profiles"]
    zero_income = int(profiles["MONTHLY_INCOME_MAD"].le(0).sum())
    financial_checks: dict[str, Any] = {
        "monthly_income_nonpositive_rows": zero_income,
        "household_expense_ratio_gt_1": int(profiles["HOUSEHOLD_EXPENSE_RATIO"].gt(1).sum()),
        "household_expense_ratio_gt_2": int(profiles["HOUSEHOLD_EXPENSE_RATIO"].gt(2).sum()),
        "household_expense_ratio_gt_5": int(profiles["HOUSEHOLD_EXPENSE_RATIO"].gt(5).sum()),
        "savings_to_income_gt_1": int(profiles["SAVINGS_TO_MONTHLY_INCOME"].gt(1).sum()),
        "savings_to_income_gt_5": int(profiles["SAVINGS_TO_MONTHLY_INCOME"].gt(5).sum()),
        "credit_to_annual_income_gt_5": int(applications["CREDIT_TO_ANNUAL_INCOME"].gt(5).sum()),
        "debt_to_income_ratio_gt_5": int(applications["DEBT_TO_INCOME_RATIO"].gt(5).sum()),
    }
    ratio_checks: dict[str, Any] = {}
    formulas = {
        "household_income_identity": (profiles["HOUSEHOLD_MONTHLY_INCOME_MAD"],
                                      profiles["MONTHLY_INCOME_MAD"] + profiles["ADDITIONAL_MONTHLY_INCOME_MAD"]),
        "total_monthly_commitments_identity": (
            profiles["TOTAL_MONTHLY_COMMITMENTS_MAD"],
            profiles["MONTHLY_EXPENSES_MAD"] + profiles["OTHER_MONTHLY_PAYMENTS_MAD"],
        ),
        "disposable_income_identity": (profiles["DISPOSABLE_INCOME_MAD"],
                                       profiles["HOUSEHOLD_MONTHLY_INCOME_MAD"] - profiles["TOTAL_MONTHLY_COMMITMENTS_MAD"]),
        "savings_ratio_vs_household_income": (profiles["SAVINGS_TO_MONTHLY_INCOME"],
                                              profiles["SAVINGS_MAD"] / profiles["HOUSEHOLD_MONTHLY_INCOME_MAD"].replace(0, np.nan)),
        # The stored field is the share of household income consumed by total
        # monthly commitments, not by MONTHLY_EXPENSES_MAD alone. The source
        # values have NUMERIC(12,4) precision, so compare to that rounding.
        "household_expense_ratio_vs_commitments_over_household_income": (
            profiles["HOUSEHOLD_EXPENSE_RATIO"],
            np.round(
                profiles["TOTAL_MONTHLY_COMMITMENTS_MAD"]
                / profiles["HOUSEHOLD_MONTHLY_INCOME_MAD"].replace(0, np.nan),
                4,
            ),
        ),
    }
    for name, (actual, candidate) in formulas.items():
        difference = (actual - candidate).abs().replace([np.inf, -np.inf], np.nan).dropna()
        ratio_checks[name] = {
            "rows_compared": int(len(difference)),
            "within_1e-4": int(difference.le(1e-4).sum()),
            "mean_absolute_difference": float(difference.mean()) if len(difference) else None,
            "max_absolute_difference": float(difference.max()) if len(difference) else None,
            "validated_as_formula": bool(len(difference) and difference.le(1e-4).all()),
        }

    outlier_report = []
    for table, frame in frames.items():
        outlier_report.extend({"table": table, **row} for row in _outliers(frame))

    report = {
        "dataset": {"description": "Jeu synthétique pédagogique; provenance/générateur externe non documentés.",
                    "tables": table_quality, "total_rows_across_tables": int(sum(x["rows"] for x in table_quality))},
        "relationships": relationships,
        "target": {"column": "TARGET", "definition": "1=défaut observé dans le scénario synthétique; 0=aucun défaut observé",
                   "distribution": target_dist, "class_imbalance_ratio_majority_to_minority": float(target_counts.max()/target_counts.min())},
        "financial_checks": financial_checks,
        "formula_checks": ratio_checks,
        "outliers": outlier_report,
        "prediction_cutoff": "Intake de la demande, avant tarification/décision et tout remboursement.",
        "availability_assumptions": [
            "Le profil financier est supposé fourni pour la demande; les CSV ne contiennent pas de date as-of.",
            "Seuls les champs listés dans src/ml/train_model.py sont admis dans le baseline.",
            "Taux, mensualité estimée et ratios absents de l'allowlist du modèle, TARGET_LABEL, scénarios, remboursements, bureau et historique sont exclus.",
        ],
        "outlier_policy": "Détection et rapport uniquement; pas de suppression automatique.",
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table_quality).drop(columns="columns").to_csv(reports_dir / "data_quality_tables.csv", index=False)
    pd.DataFrame(relationships).to_csv(reports_dir / "data_relationships.csv", index=False)
    pd.DataFrame(outlier_report).to_csv(reports_dir / "data_outliers_iqr.csv", index=False)
    (reports_dir / "data_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Sans défaut (0)", "Défaut (1)"], [target_counts.loc[0], target_counts.loc[1]], color=["#4472C4", "#C0504D"])
    ax.set(title="Répartition de la cible synthétique", ylabel="Nombre de demandes")
    for i, count in enumerate([target_counts.loc[0], target_counts.loc[1]]):
        ax.text(i, count, f"{count:,} ({count/len(target):.1%})", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(reports_dir / "target_distribution.png", dpi=160)
    plt.close(fig)

    ratios = profiles[["HOUSEHOLD_EXPENSE_RATIO", "SAVINGS_TO_MONTHLY_INCOME"]].replace([np.inf, -np.inf], np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(ratios["HOUSEHOLD_EXPENSE_RATIO"].dropna().clip(upper=5), bins=40, color="#4472C4")
    axes[0].set(title="Ratio de dépenses (affichage plafonné à 5)", xlabel="HOUSEHOLD_EXPENSE_RATIO")
    axes[1].hist(ratios["SAVINGS_TO_MONTHLY_INCOME"].dropna().clip(upper=10), bins=40, color="#70AD47")
    axes[1].set(title="Ratio d'épargne (affichage plafonné à 10)", xlabel="SAVINGS_TO_MONTHLY_INCOME")
    fig.tight_layout()
    fig.savefig(reports_dir / "financial_ratio_distributions.png", dpi=160)
    plt.close(fig)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS)
    args = parser.parse_args()
    result = audit(args.raw_dir, args.reports_dir)
    print(f"Audit terminé : {len(result['dataset']['tables'])} tables; TARGET=1 rate="
          f"{result['target']['distribution']['1']['rate']:.2%}; rapports dans {args.reports_dir}")
    invalid_fk = [item for item in result["relationships"] if not item["valid"]]
    if invalid_fk:
        raise SystemExit(f"Références orphelines trouvées: {invalid_fk}")


if __name__ == "__main__":
    main()
