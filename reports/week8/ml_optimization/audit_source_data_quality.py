"""Reproducible Week 8 data provenance and date consistency audit.

Reads source CSVs without modifying them. Writes only derived audit artifacts
under reports/week8/ml_optimization. The derived delay is a calendar-date
difference, not a claim about the source system's unobserved timestamps.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
OUT = Path(__file__).resolve().parent
DERIVED = OUT / "derived"
DERIVED.mkdir(parents=True, exist_ok=True)

ACTIVE = [
    ("CREDIT_TYPE", "credit_applications", "Champ de demande; sémantiquement présent à l'intake, sans journal de saisie."),
    ("AMOUNT_REQUESTED_MAD", "credit_applications", "Montant demandé; sémantiquement présent à l'intake, sans journal de saisie."),
    ("CREDIT_TERM_MONTHS", "credit_applications", "Durée demandée; sémantiquement présente à l'intake, sans journal de saisie."),
    ("MONTHLY_INCOME_MAD", "financial_profiles", "Snapshot sans date as-of, de création ou d'ingestion."),
    ("MONTHLY_EXPENSES_MAD", "financial_profiles", "Snapshot sans date as-of, de création ou d'ingestion."),
    ("EXISTING_DEBT_MAD", "financial_profiles", "Snapshot sans date as-of, de création ou d'ingestion."),
    ("OTHER_MONTHLY_PAYMENTS_MAD", "financial_profiles", "Snapshot sans date as-of, de création ou d'ingestion."),
    ("SAVINGS_MAD", "financial_profiles", "Snapshot sans date as-of, de création ou d'ingestion."),
    ("AVG_ACCOUNT_BALANCE_MAD", "financial_profiles", "Snapshot sans fenêtre de calcul, date as-of ou date d'ingestion."),
    ("INCOME_SOURCE", "financial_profiles", "Snapshot sans date as-of, de création ou d'ingestion."),
    ("MONTHLY_FAMILY_EXPENSES_MAD", "financial_profiles", "Snapshot ajouté dans l'enrichissement v2.0, sans date as-of."),
    ("ADDITIONAL_MONTHLY_INCOME_MAD", "financial_profiles", "Snapshot ajouté dans l'enrichissement v2.0, sans date as-of."),
]


def auc_or_nan(y: pd.Series, x: pd.Series) -> float:
    mask = y.notna() & x.notna()
    if mask.sum() == 0 or y[mask].nunique() != 2 or x[mask].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y[mask].astype(int), x[mask].astype(float)))


def association_rows(name: str, grouped: pd.DataFrame, features: list[str], label: str) -> list[dict]:
    rows = []
    for feature in features:
        clean = grouped[[label, feature]].dropna()
        means = clean.groupby(label)[feature].mean().to_dict()
        medians = clean.groupby(label)[feature].median().to_dict()
        rows.append({
            "source_group": name,
            "feature": feature,
            "clients_with_value": int(len(clean)),
            "target0_mean": float(means.get(0, np.nan)),
            "target1_mean": float(means.get(1, np.nan)),
            "target0_median": float(medians.get(0, np.nan)),
            "target1_median": float(medians.get(1, np.nan)),
            "univariate_roc_auc_descriptive_only": auc_or_nan(clean[label], clean[feature]),
            "used_for_model_selection": False,
        })
    return rows


def main() -> None:
    # Exact primary chronological split boundary: first 80% of unique dates;
    # the final historical-test dates are excluded from label association checks.
    apps = pd.read_csv(RAW / "credit_applications.csv", parse_dates=["APPLICATION_DATE"])
    apps = apps[["SK_ID_CURR", "APPLICATION_DATE", "TARGET"]].drop_duplicates("SK_ID_CURR")
    unique_dates = np.sort(apps.APPLICATION_DATE.dropna().unique())
    early_cut = unique_dates[int(len(unique_dates) * 0.80)]
    early_apps = apps.loc[apps.APPLICATION_DATE < early_cut].copy()

    # Derive transparent date-level values; retain the conflicting source value.
    repayments = pd.read_csv(RAW / "repayments.csv", parse_dates=["DUE_DATE", "PAYMENT_DATE"])
    repayments["DATE_DIFFERENCE_DAYS"] = (repayments.PAYMENT_DATE - repayments.DUE_DATE).dt.days
    source_delay = pd.to_numeric(repayments.PAYMENT_DELAY_DAYS, errors="coerce")
    mismatch = source_delay.ne(repayments.DATE_DIFFERENCE_DAYS)
    same_day_negative = repayments.PAYMENT_DATE.eq(repayments.DUE_DATE) & source_delay.lt(0)
    repayments["DATE_DERIVATION_STATUS"] = np.select(
        [~mismatch, same_day_negative],
        ["MATCH", "SAME_CALENDAR_DATE_WITH_NEGATIVE_SOURCE_DELAY"],
        default="OTHER_MISMATCH",
    )
    repayments[[
        "SK_ID_INSTALMENT", "DUE_DATE", "PAYMENT_DATE", "PAYMENT_DELAY_DAYS",
        "DATE_DIFFERENCE_DAYS", "DATE_DERIVATION_STATUS",
    ]].to_csv(DERIVED / "repayments_date_derived.csv", index=False)

    strict_prior = repayments.merge(early_apps, on="SK_ID_CURR", how="inner", validate="many_to_one")
    strict_prior = strict_prior.loc[
        strict_prior.DUE_DATE.lt(strict_prior.APPLICATION_DATE)
        & strict_prior.PAYMENT_DATE.lt(strict_prior.APPLICATION_DATE)
    ].copy()
    strict_mismatch = pd.to_numeric(strict_prior.PAYMENT_DELAY_DAYS, errors="coerce").ne(strict_prior.DATE_DIFFERENCE_DAYS)
    all_strict_prior = repayments.merge(apps, on="SK_ID_CURR", how="inner", validate="many_to_one")
    all_strict_prior = all_strict_prior.loc[
        all_strict_prior.DUE_DATE.lt(all_strict_prior.APPLICATION_DATE)
        & all_strict_prior.PAYMENT_DATE.lt(all_strict_prior.APPLICATION_DATE)
    ]
    all_strict_mismatch = pd.to_numeric(all_strict_prior.PAYMENT_DELAY_DAYS, errors="coerce").ne(all_strict_prior.DATE_DIFFERENCE_DAYS)

    # Historical application labels are used here solely for a descriptive source
    # relationship audit. They do not enter training, feature, or threshold choice.
    relations: list[dict] = []
    for group_name, frame in [
        ("repayment_pre_application", strict_prior),
        ("repayment_post_application", repayments.merge(early_apps, on="SK_ID_CURR", how="inner", validate="many_to_one").query("DUE_DATE >= APPLICATION_DATE or PAYMENT_DATE >= APPLICATION_DATE")),
    ]:
        if group_name.endswith("pre_application"):
            r = frame
        else:
            r = frame
        agg = r.assign(
            _late=r.DATE_DIFFERENCE_DAYS.gt(0).astype(int),
            _partial=r.IS_PARTIAL_PAYMENT.astype(float),
        ).groupby("SK_ID_CURR").agg(
            repayment_count=("SK_ID_INSTALMENT", "size"),
            mean_date_delay=("DATE_DIFFERENCE_DAYS", "mean"),
            late_rate=("_late", "mean"),
            late_count=("_late", "sum"),
            partial_rate=("_partial", "mean"),
            amount_due=("AMOUNT_DUE_MAD", "sum"),
            amount_paid=("AMOUNT_PAID_MAD", "sum"),
        ).reindex(early_apps.SK_ID_CURR)
        agg["paid_to_due_ratio"] = agg.amount_paid / agg.amount_due.replace(0, np.nan)
        agg["TARGET"] = early_apps.set_index("SK_ID_CURR").TARGET.reindex(agg.index)
        relations.extend(association_rows(group_name, agg, [
            "repayment_count", "mean_date_delay", "late_rate", "late_count", "partial_rate", "paid_to_due_ratio",
        ], "TARGET"))

    # Strictly prior bureau and credit-history snapshots; these associations do
    # not establish snapshot availability or causal/operational provenance.
    bureau = pd.read_csv(RAW / "bureau_monthly.csv", parse_dates=["MONTH_DATE"])
    bureau = bureau.merge(early_apps, on="SK_ID_CURR", how="inner", validate="many_to_one")
    bureau = bureau.loc[bureau.MONTH_DATE.lt(bureau.APPLICATION_DATE)].sort_values(["SK_ID_CURR", "MONTH_DATE"])
    latest_bureau = bureau.groupby("SK_ID_CURR", as_index=False).tail(1).set_index("SK_ID_CURR")
    latest_bureau["TARGET"] = early_apps.set_index("SK_ID_CURR").TARGET.reindex(latest_bureau.index)
    relations.extend(association_rows("bureau_latest_before_application", latest_bureau,
        ["UTILIZATION_RATE", "ACCOUNT_BALANCE_MAD", "OVERDUE_AMOUNT_MAD", "ACTIVE_CREDIT_COUNT", "MISSED_PAYMENT_COUNT_12M"], "TARGET"))

    credit = pd.read_csv(RAW / "credit_history.csv", parse_dates=["CREDIT_START_DATE"])
    credit = credit.merge(early_apps, on="SK_ID_CURR", how="inner", validate="many_to_one")
    credit = credit.loc[credit.CREDIT_START_DATE.lt(credit.APPLICATION_DATE)]
    credit_agg = credit.groupby("SK_ID_CURR").agg(
        prior_credit_count=("SK_ID_BUREAU", "size"),
        prior_original_amount_mean=("CREDIT_AMOUNT_MAD", "mean"),
        prior_term_mean=("CREDIT_TERM_MONTHS", "mean"),
        prior_max_overdue_mean=("OVERDUE_DAYS_MAX", "mean"),
        prior_outstanding_mean=("OUTSTANDING_BALANCE_MAD", "mean"),
    )
    credit_agg["TARGET"] = early_apps.set_index("SK_ID_CURR").TARGET.reindex(credit_agg.index)
    relations.extend(association_rows("credit_history_start_before_application", credit_agg,
        ["prior_credit_count", "prior_original_amount_mean", "prior_term_mean", "prior_max_overdue_mean", "prior_outstanding_mean"], "TARGET"))
    pd.DataFrame(relations).to_csv(OUT / "source_target_associations_descriptive.csv", index=False)

    # Audit all active inputs against the source table and time evidence in repo.
    app_cols = set(pd.read_csv(RAW / "credit_applications.csv", nrows=0).columns)
    prof_cols = set(pd.read_csv(RAW / "financial_profiles.csv", nrows=0).columns)
    availability = []
    for feature, source, evidence in ACTIVE:
        exists = feature in (app_cols if source == "credit_applications" else prof_cols)
        status = "INTAKE_SEMANTICS_ONLY_NO_CAPTURE_LOG" if source == "credit_applications" else "UNCERTAIN_NO_ASOF_OR_SNAPSHOT_PROVENANCE"
        availability.append({"feature": feature, "source_table": source, "source_column_exists": exists,
            "availability_status": status, "evidence_and_limit": evidence,
            "present_at_intake_proven_by_system_audit": False})
    pd.DataFrame(availability).to_csv(OUT / "active_model_12_availability.csv", index=False)

    flags = pd.to_numeric(repayments.IS_LATE_PAYMENT, errors="coerce")
    late_from_date = repayments.DATE_DIFFERENCE_DAYS.gt(0).astype(int)
    summary = {
        "raw_inputs_sha256": {
            name: hashlib.sha256((RAW / name).read_bytes()).hexdigest()
            for name in ["credit_applications.csv", "repayments.csv", "credit_history.csv", "bureau_monthly.csv"]
        },
        "raw_csv_modified": False,
        "generator_or_versioned_generation_source_found": False,
        "git_data_provenance": "All raw CSVs first appear in commit f0f7763 (2026-11-18); no generator script/source, seed, upstream URL or file-level provenance is present in project history.",
        "application_clients_total": int(len(apps)),
        "early_non_test_applications_used_for_label_association": int(len(early_apps)),
        "early_non_test_date_boundary_exclusive": str(pd.Timestamp(early_cut).date()),
        "reserved_final_20pct_dates_used_for_label_association": False,
        "repayment_rows": int(len(repayments)),
        "source_delay_matches_calendar_date_difference": int((~mismatch).sum()),
        "source_delay_mismatches": int(mismatch.sum()),
        "source_delay_mismatch_percent": float(mismatch.mean() * 100),
        "mismatches_on_same_calendar_date_with_negative_source_delay": int(same_day_negative.sum()),
        "mismatches_other_than_same_day_negative": int((mismatch & ~same_day_negative).sum()),
        "positive_date_difference_rows_matching_source_delay": int(((repayments.DATE_DIFFERENCE_DAYS > 0) & (~mismatch)).sum()),
        "late_flag_matches_calendar_date_sign_all_rows": bool(flags.eq(late_from_date).all()),
        "strict_prior_repayment_rows_early_apps": int(len(strict_prior)),
        "strict_prior_delay_mismatches_early_apps": int(strict_mismatch.sum()),
        "strict_prior_repayment_rows_all_apps": int(len(all_strict_prior)),
        "strict_prior_delay_mismatches_all_apps": int(all_strict_mismatch.sum()),
        "correction_decision": "Provide an explicitly date-derived audit column and retain the source value. Do not overwrite or use it as proof of as-of availability; same-day negative source delays remain unresolved because time-of-day/source rule/generator are absent.",
    }
    (OUT / "source_data_quality_findings.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
