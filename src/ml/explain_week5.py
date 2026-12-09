"""Validation-only SHAP explanations and error/group analysis for week 5."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def generate_explanations(model_path: Path = ROOT / "models/week5/final_model.joblib",
                          data_dir: Path = ROOT / "data/raw",
                          reports_dir: Path = ROOT / "reports/week5",
                          max_explain: int = 160,
                          max_local: int = 5) -> dict[str, Any]:
    """Use a model-agnostic permutation explainer on original business features.

    Samples are from the later validation segment, never from the final test.
    Explanations describe model associations and are not causal or policy rules.
    """
    import shap
    from src.ml.xai_encoding import make_codebook, encode_frame, decode_frame, save_codebook

    reports_dir.mkdir(parents=True, exist_ok=True)
    model = joblib.load(model_path)
    validation = pd.read_csv(reports_dir / "validation_predictions.csv")
    X = validation.loc[:, model.features]
    p_all = validation["probability_default"].to_numpy()
    y_all = validation["y_true"].to_numpy(dtype=int)
    pred_all = validation["predicted_default"].to_numpy(dtype=int)
    # Stable, seeded subset keeps the CPU cost bounded and documented.
    sampled_indices = X.sample(n=min(max_explain, len(X)), random_state=42).index.to_numpy()
    sample = X.loc[sampled_indices].reset_index(drop=True)
    p, y, pred = p_all[sampled_indices], y_all[sampled_indices], pred_all[sampled_indices]
    background = pd.read_csv(data_dir / "financial_profiles.csv")
    app = pd.read_csv(data_dir / "credit_applications.csv")
    train_cfg = json.loads((reports_dir / "week5_config.json").read_text(encoding="utf-8"))
    # Background comes only from rows before the original train/validation boundary.
    train_end = pd.Timestamp(train_cfg["split"]["train"]["date_end"])
    app["APPLICATION_DATE"] = pd.to_datetime(app["APPLICATION_DATE"])
    train_applications = app.loc[app.APPLICATION_DATE <= train_end, ["SK_ID_CURR", "CREDIT_TYPE",
        "AMOUNT_REQUESTED_MAD", "CREDIT_TERM_MONTHS"]]
    bg = train_applications.merge(background, on="SK_ID_CURR", how="inner", validate="one_to_one")
    bg = bg.loc[:, model.features]
    if bg.empty:
        raise ValueError("Aucun profil financier d'entraînement pour le fond SHAP")
    codebook = make_codebook(bg, sample)
    bg = bg.sample(n=min(30, len(bg)), random_state=42).reset_index(drop=True)
    models_folder = model_path.parent
    models_folder.mkdir(parents=True, exist_ok=True)
    bg.to_csv(models_folder / "shap_background.csv", index=False)
    save_codebook(codebook, models_folder / "shap_category_codes.json")
    encoded_bg = encode_frame(bg, codebook)
    encoded_sample = encode_frame(sample, codebook)

    def predict_raw(values: Any) -> np.ndarray:
        frame = decode_frame(values, model.features, codebook)
        return model.predict_proba(frame)[:, 1]

    explainer = shap.PermutationExplainer(predict_raw, encoded_bg)
    explanation = explainer(encoded_sample, max_evals=2 * len(model.features) + 1)
    # Raw-column inputs preserve mapping to original business names and categories.
    if explanation.values.ndim != 2 or explanation.values.shape[1] != len(model.features):
        raise ValueError(f"Dimensions SHAP inattendues: {explanation.values.shape}")
    explanation.feature_names = model.features
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.tight_layout(); plt.savefig(reports_dir / "shap_beeswarm.png", dpi=160, bbox_inches="tight"); plt.close()
    plt.figure()
    shap.plots.bar(explanation, max_display=12, show=False)
    plt.tight_layout(); plt.savefig(reports_dir / "shap_global_bar.png", dpi=160, bbox_inches="tight"); plt.close()
    shap.summary_plot(explanation.values, encoded_sample, feature_names=model.features,
        plot_type="dot", show=False, max_display=12)
    plt.tight_layout(); plt.savefig(reports_dir / "shap_summary.png", dpi=160, bbox_inches="tight"); plt.close()

    mean_abs = np.abs(explanation.values).mean(axis=0)
    global_importance = pd.DataFrame({"feature": model.features,
        "mean_absolute_shap_probability": mean_abs}).sort_values(
            "mean_absolute_shap_probability", ascending=False)
    global_importance.to_csv(reports_dir / "shap_global_importance.csv", index=False)

    # Select risk-band examples from validation predictions.
    indices: dict[str, int] = {}
    indices["faible"] = int(np.argmin(np.abs(p - min(model.risk_thresholds[0] / 2, .05))))
    mid_target = sum(model.risk_thresholds) / 2
    indices["intermediaire"] = int(np.argmin(np.abs(p - mid_target)))
    true_positives = np.flatnonzero((y == 1) & (pred == 1))
    indices["eleve"] = int(true_positives[np.argmax(p[true_positives])]) if len(true_positives) else int(np.argmax(p))
    fp = np.flatnonzero((y == 0) & (pred == 1))
    fn = np.flatnonzero((y == 1) & (pred == 0))
    if len(fp): indices["faux_positif"] = int(fp[np.argmax(p[fp])])
    if len(fn): indices["faux_negatif"] = int(fn[np.argmin(p[fn])])
    local_rows = []
    for label, row_idx in indices.items():
        row_exp = explanation[row_idx]
        vals = np.asarray(row_exp.values).reshape(-1)
        top = np.argsort(np.abs(vals))[::-1]
        for j in top:
            local_rows.append({"case": label, "feature": model.features[j],
                "SK_ID_CURR": int(validation.iloc[int(sampled_indices[row_idx])]["SK_ID_CURR"]),
                "feature_value": str(sample.iloc[row_idx, j]), "shap_contribution": float(vals[j]),
                "direction": "augmente le score" if vals[j] > 0 else "diminue le score" if vals[j] < 0 else "neutre",
                "probability_default": float(p[row_idx]), "y_true": int(y[row_idx]),
                "predicted_default": int(pred[row_idx]), "base_value": float(np.asarray(row_exp.base_values).ravel()[0])})
        shap.plots.waterfall(row_exp, max_display=12, show=False)
        plt.tight_layout(); plt.savefig(reports_dir / f"shap_waterfall_{label}.png", dpi=160, bbox_inches="tight"); plt.close()
    locals_df = pd.DataFrame(local_rows)
    locals_df.to_csv(reports_dir / "shap_local_contributions.csv", index=False)
    payload = {"explainer": "SHAP PermutationExplainer on original features",
        "background_rows": len(bg), "explained_rows": len(sample),
        "source_partition": "later validation segment; background from training dates",
        "categorical_codebook": codebook,
        "model": train_cfg["selected_model"], "calibration": train_cfg["selected_calibration"],
        "threshold": model.threshold, "risk_bands_experimental": list(model.risk_thresholds),
        "examples": {k: {"row_index_in_validation_prediction_file": int(sampled_indices[v]),
            "probability_default": float(p[v]), "observed_default": int(y[v]),
            "predicted_default": int(pred[v]), "risk_level": model.risk_level(float(p[v]))}
            for k, v in indices.items()},
        "global_top_features": global_importance.head(12).to_dict(orient="records"),
        "limitations": ["SHAP contributions describe this fitted model, not causal effects.",
            "The source dataset is synthetic; these explanations do not establish real banking behavior.",
            "Permutation explanations are approximate and depend on the sampled background."]}
    (reports_dir / "shap_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def analyze_errors(reports_dir: Path = ROOT / "reports/week5",
                   data_dir: Path = ROOT / "data/raw") -> dict[str, Any]:
    """Measure validation errors and synthetic subgroup rates; no test-set slicing."""
    pred = pd.read_csv(reports_dir / "validation_predictions.csv")
    pred["error_type"] = np.select([
        (pred.y_true == 0) & (pred.predicted_default == 1),
        (pred.y_true == 1) & (pred.predicted_default == 0)], ["faux_positif", "faux_negatif"], default="correct")
    pred["income_band"] = pd.qcut(pred.MONTHLY_INCOME_MAD, q=4, duplicates="drop").astype(str)
    pred["income_zero"] = np.where(pred.MONTHLY_INCOME_MAD.fillna(0) <= 0, "revenu nul/non positif", "revenu positif")
    pred.to_csv(reports_dir / "validation_error_cases.csv", index=False)
    groups = ["CREDIT_TYPE", "INCOME_SOURCE", "income_band", "income_zero"]
    client_cols = ["SK_ID_CURR", "AGE", "GENDER", "EDUCATION_LEVEL", "EMPLOYMENT_STATUS"]
    clients = pd.read_csv(data_dir / "clients.csv", usecols=client_cols)
    pred = pred.merge(clients, on="SK_ID_CURR", how="left", validate="one_to_one")
    pred["age_band"] = pd.cut(pred.AGE, bins=[0, 25, 35, 45, 55, 120],
        labels=["<=25", "26-35", "36-45", "46-55", "56+"]).astype("object").fillna("inconnu")
    groups += ["AGE", "GENDER", "EDUCATION_LEVEL", "EMPLOYMENT_STATUS", "age_band"]
    rows = []
    for group in groups:
        for value, frame in pred.groupby(group, dropna=False, observed=True):
            if len(frame) < 30:
                continue
            actual_default = frame.y_true.eq(1)
            rows.append({"group_variable": group, "group": str(value), "rows": len(frame),
                "default_rate": float(actual_default.mean()),
                "recall_default": float(frame.loc[actual_default, "predicted_default"].mean()) if actual_default.any() else np.nan,
                "false_negative_count": int(((frame.y_true == 1) & (frame.predicted_default == 0)).sum()),
                "false_positive_rate": float(frame.loc[frame.y_true == 0, "predicted_default"].mean()) if (frame.y_true == 0).any() else np.nan,
                "false_positive_count": int(((frame.y_true == 0) & (frame.predicted_default == 1)).sum())})
    group_metrics = pd.DataFrame(rows)
    group_metrics.to_csv(reports_dir / "validation_group_error_rates.csv", index=False)
    error_counts = pred.error_type.value_counts().to_dict()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    pd.Series(error_counts).reindex(["correct", "faux_positif", "faux_negatif"], fill_value=0).plot(kind="bar", ax=axes[0], color=["#4c956c", "#e9c46a", "#e76f51"])
    axes[0].set(title="Erreurs sur validation", ylabel="Nombre", xlabel="")
    subgroup = group_metrics[group_metrics.group_variable.isin(["GENDER", "age_band", "INCOME_SOURCE", "CREDIT_TYPE"])]
    if not subgroup.empty:
        tab = subgroup.pivot_table(index=["group_variable", "group"], values="recall_default").dropna()
        tab.plot(kind="bar", ax=axes[1], legend=False, color="#457b9d")
        axes[1].set(title="Recall défaut par groupe (synthétique)", ylabel="Recall défaut", xlabel="")
        axes[1].tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(reports_dir / "validation_group_error_rates.png", dpi=150); plt.close(fig)
    report = {"source_partition": "later validation segment only", "error_counts": error_counts,
        "false_negatives_are_missed_defaults": True,
        "group_minimum_rows": 30,
        "caveats": ["Dataset synthétique; subgroup rates are not evidence of real population bias.",
            "Small groups under 30 rows are omitted.",
            "Group differences are descriptive and do not establish causality."]}
    (reports_dir / "error_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = generate_explanations()
    errors = analyze_errors()
    print(json.dumps({"shap": result, "errors": errors}, ensure_ascii=False, indent=2))
