# RF-B nested grouped calibration study

## Protocol and limitations

Fixed RF-B hyperparameters; no hyperparameter search. The 24,000-row development split was reconstructed with the original stratified 80/20 split (seed 42). The historical 6,000-row holdout, already consulted in an earlier phase, was excluded. Outer evaluation uses three `StratifiedGroupKFold` folds (seed 2026), grouping identical profiles on raw predictors. In each outer training fold, group-disjoint partitions were used for RF fitting, calibration and threshold selection. The outer fold alone evaluates probabilities. The reported metrics are nested OOF development estimates, not independent external validation.

RF parameters: 250 trees, depth 6, leaf minimum 20, split minimum 10, `max_features=0.6`, `class_weight=None`, seed 42, one thread. Preprocessing remains inside the sklearn pipeline. The source target and identifiers are excluded from the 67 predictor columns. Ratios are deterministic row-local transformations of the six published months; no future/target values are used in feature creation.

Calibration methods fit only on the inner calibration partition of each outer fold. Thresholds were selected on a separate inner group partition by maximizing F2 subject to an empirical FPR at most 20%; the outer fold did not select either calibration or threshold. The median of the three inner thresholds is reported as a descriptive threshold. It is not an approved business policy. The later saved candidate threshold is fitted on a separate grouped split inside all 24,000 development rows; candidate threshold metrics are in the manifest but are not independent evaluation.

## Nested OOF results

At 0.5, thresholds are identical across methods; at the operating point each outer fold uses its threshold selected internally. Confusion format is `[[TN,FP],[FN,TP]]`.

| Method | ROC-AUC | AP | Brier | Log loss | Threshold 0.5: P / R / F1 / F2 / FPR | Inner FPR20 threshold median | OOF operating point: P / R / F1 / F2 / FPR | Confusion |
|---|---:|---:|---:|---:|---|---:|---|---|
| Raw | 0.78267 | 0.55458 | 0.13395 | 0.42737 | 0.68588 / 0.35412 / 0.46708 / 0.39204 / 0.04606 | 0.22678 | 0.47690 / 0.62611 / 0.54141 / 0.58924 / 0.19507 | `[[15045,3646],[1985,3324]]` |
| Sigmoid | 0.78278 | 0.55312 | 0.13395 | 0.42747 | 0.68235 / 0.36335 / 0.47419 / 0.40082 / 0.04804 | 0.23788 | 0.48277 / 0.62272 / 0.54388 / 0.58859 / 0.18950 | `[[15149,3542],[2003,3306]]` |
| Isotonic | 0.77932 | 0.54573 | 0.13492 | 0.44615 | 0.66611 / 0.37691 / 0.48141 / 0.41275 / 0.05366 | 0.24000 | 0.48247 / 0.61951 / 0.54247 / 0.58621 / 0.18875 | `[[15163,3528],[2020,3289]]` |

At threshold 0.5, raw RF-B Recall is 0.3541. Lower thresholds increase Recall but also false positives. Sigmoid has effectively unchanged Brier and slightly worse AP than raw; isotonic is worse on AP, Brier and Log loss. Calibration does not warrant replacing raw probabilities in this experiment. Under the inner FPR≤20% selection policy, all three methods produce roughly 0.62–0.63 Recall, with empirical outer OOF FPR near but not guaranteed to be below 20% due fold variability. FPR20 is only an experimental constraint.

## Candidate decision

The candidate uses the unchanged RF architecture with no calibration, as the nested results do not show a reliable probabilistic improvement from sigmoid or isotonic. Its threshold is selected from a separate group holdback within development. It is saved under `models/uci_taiwan/final_candidate/` and is **not active**. The OOF summary supports a developmental comparison only; the original 6,000 rows are not described as fresh validation.

## Explanation

SHAP TreeExplainer values were computed for the raw Random Forest probability after preprocessing, not for a calibrated probability. Top transformed features by mean absolute SHAP include latest positive delay, maximum positive delay, number of delinquent months, any-delay indicator and payment-sum-to-bill-sum ratio. Four local records are labelled TP, TN, FP and FN in `shap_case_metadata.csv`; their contributions are in `shap_individual_tp_tn_fp_fn_raw.csv`. These are model associations, not causal effects.

## Artifacts

- Candidate: `models/uci_taiwan/final_candidate/uci_rf_b_calibrated_candidate.joblib` (wrapper stores `calibration_method=raw`, `calibrator=None`, selected threshold and pipeline).
- Versioned feature list and manifest in the same directory.
- OOF/fold metrics, OOF probabilities, calibration report and SHAP tables under this report directory.
- Figures: ROC, Precision–Recall, calibration and raw model SHAP beeswarm in `figures/`.
- PostgreSQL: three registry entries and three `nested_grouped_oof` metric records; 24,000 actual OOF probabilities per method under context `oof_nested_grouped_v1`. No training-row predictions or fictitious predictions were loaded.

No model was activated. No Power BI or frontend change was made. No new test set or external validation is claimed.
