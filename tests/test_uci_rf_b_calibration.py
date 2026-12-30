import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/week8/uci_taiwan/rf_b_calibration"
MODEL = ROOT / "models/uci_taiwan/final_candidate"


def test_nested_calibration_outputs_are_complete_and_test_excluded():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert {row["method"] for row in summary} == {"raw", "sigmoid", "isotonic"}
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    assert len(oof) == 24_000 * 3
    assert set(oof.method) == {"raw", "sigmoid", "isotonic"}
    assert oof.groupby("method").size().to_dict() == {"isotonic": 24_000, "raw": 24_000, "sigmoid": 24_000}
    assert oof.groupby("method").ID.nunique().eq(24_000).all()
    manifest = json.loads((MODEL / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["development_rows"] == 24_000 and manifest["holdout_rows_excluded"] == 6_000
    assert manifest["selected_method"] == "raw"


def test_candidate_artifact_and_shap_are_reproducible():
    artifact = joblib.load(MODEL / "uci_rf_b_calibrated_candidate.joblib")
    assert artifact["calibration_method"] == "raw"
    assert artifact["calibrator"] is None
    assert len(artifact["features"]) == 67
    assert (OUT / "shap_global_raw.csv").exists()
    assert (OUT / "shap_individual_tp_tn_fp_fn_raw.csv").exists()
    assert (OUT / "figures/roc.png").exists()
    assert (OUT / "figures/precision_recall.png").exists()
    assert (OUT / "figures/calibration.png").exists()
