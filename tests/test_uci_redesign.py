from pathlib import Path
from types import SimpleNamespace

from src.web import uci_api


ROOT = Path(__file__).resolve().parents[1]


def _row(**values):
    return SimpleNamespace(_mapping=values)


def test_business_navigation_and_responsive_design_are_present():
    html = (ROOT / "web/uci/index.html").read_text(encoding="utf-8")
    css = (ROOT / "web/uci/styles.css").read_text(encoding="utf-8")
    js = (ROOT / "web/uci/app.js").read_text(encoding="utf-8")
    for page in ("dashboard", "portfolio", "clients", "scoring", "factors", "history", "reports", "governance", "help"):
        assert f'data-page="{page}"' in html
    assert "dashboard-hero" in html and "score-empty-mark" in css
    assert "Analyste risque" not in html
    assert "Performances du modèle" in html
    assert "@media(max-width:650px)" in css
    assert all(color in css for color in ("#35143D", "#873EBD", "#C94F94", "#F4D4E7", "#FFF8FC", "#FFFFFF"))
    assert all(color not in css for color in ("#14283F", "#287D8E", "#D4A853", "#6366F1", "#9464C5", "#D88BA7", "#EBDDF5", "#FCF6FA"))
    assert "Campagnes ML" not in html and "data-week" not in html
    assert "model-summary" in html and "confusion-visual" in html
    assert "<details class=\"tech-details\"" in html
    assert "server-warning" in html
    assert "v.build!==ui" in js and "data-ui-build=\"__APP_BUILD__\"" in html
    assert "prefers-reduced-motion" in css
    assert "payment_status" in js and "age_segments" in js


def test_dashboard_adds_only_aggregated_portfolio_segments(monkeypatch):
    responses = [
        [_row(clients=30000, defaults=6636, default_rate=0.2212)],
        [_row(default_next_month=1, clients=6636)],
        [_row(default_next_month=1, clients=6636, mean_limit=130110)],
        [_row(period_label="2005-04", default_next_month=0, mean_bill=1, mean_payment=1)],
        [_row(month_index=i, period_label=f"2005-{i+3:02d}", client_months=30000, mean_payment_status=0, mean_bill_amount=1, mean_payment_amount=1) for i in range(1, 7)],
        [_row(age_band=1, age_band_label="18–28 ans", clients=5000, defaults=1000, observed_default_rate=0.2)],
        [_row(credit_limit_band="≤ 50 000 TWD", band_order=1, clients=8000)],
        [_row(payment_status=0, observations=40000)],
    ]
    seen = []

    def fake_get_db(sql, params=None):
        seen.append(sql)
        return responses[len(seen) - 1]

    monkeypatch.setattr(uci_api, "get_db", fake_get_db)
    result = uci_api.dashboard()

    assert result["portfolio"]["clients"] == 30000
    assert result["age_segments"][0]["clients"] == 5000
    assert result["limit_segments"][0]["credit_limit_band"] == "≤ 50 000 TWD"
    assert result["payment_status"][0]["observations"] == 40000
    assert len(result["history"]) == 6
    assert len(seen) == 8
    assert all("uci_taiwan" in query for query in seen)


def test_weekly_experiments_are_returned_separately_from_archived_results():
    week8 = uci_api.experiment_summary(8)
    week9 = uci_api.experiment_summary(9)
    week10 = uci_api.experiment_summary(10)
    assert week8["source"].endswith("week8/uci_taiwan/rf_b_calibration/summary.json")
    assert week9["source"].endswith("week9/uci_taiwan/pooled_outer_metrics.csv")
    assert week10["source"].endswith("week10/uci_taiwan/targeted_optimization/comparative_metrics.csv")
    assert len(week8["rows"]) == 3
    assert any(row["candidate"] == "RF-B" for row in week9["rows"])
    assert any(row["candidate"] == "RF-B" for row in week10["rows"])
    assert len({week8["protocol"], week9["protocol"], week10["protocol"]}) == 3
    assert all("nested" in item["protocol"].lower() or "imbriqué" in item["protocol"].lower() for item in (week8, week9, week10))
    assert uci_api.experiment_summary(10)["rows"][0]["tn"] is not None


def test_new_profile_categories_require_a_choice_and_unknown_codes_are_advanced():
    html = (ROOT / "web/uci/index.html").read_text(encoding="utf-8")
    js = (ROOT / "web/uci/app.js").read_text(encoding="utf-8")
    assert 'selected disabled>Sélectionner une catégorie' in js
    assert 'Codes non documentés · avancé' in js
    assert 'value="6"' in js or "unknown=field==='EDUCATION'?[0,5,6]" in js
    assert '1 · Profil</span><span>2 · Finances</span><span>3 · Paiements</span><span>4 · Vérification</span>' in html
    assert 'span:last-child' not in js


def test_scoring_result_is_cleared_when_switching_to_a_new_profile():
    js = (ROOT / "web/uci/app.js").read_text(encoding="utf-8")
    assert "$('#new-profile').addEventListener('toggle'" in js
    assert "Nouveau profil prêt à évaluer." in js
    assert "Référence modifiée." in js
    assert "above-threshold" in js and "below-threshold" in js


def test_translated_uci_figures_are_generated_from_existing_oof_artifacts():
    root = ROOT / "web/uci/figures"
    source = (ROOT / "reports/generate_uci_web_figures.py").read_text(encoding="utf-8")
    assert "rf_b_calibration/oof_predictions.csv" in source
    assert "summary.json" in source
    for name in ("roc.png", "precision_recall.png", "calibration.png"):
        payload = (root / name).read_bytes()
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(payload) > 10_000


def test_campaign_results_are_preserved_in_academic_documentation():
    doc = (ROOT / "docs/uci_campaigns_academic.md").read_text(encoding="utf-8")
    assert all(f"Semaine {week}" in doc for week in (8, 9, 10))
    assert "reports/week8/uci_taiwan/rf_b_calibration/summary.json" in doc
    assert "reports/week9/uci_taiwan/pooled_outer_metrics.csv" in doc
    assert "reports/week10/uci_taiwan/targeted_optimization/comparative_metrics.csv" in doc


def test_quality_summary_uses_real_etl_report_values():
    quality = uci_api.quality_summary()
    assert quality["rows"] == 30000
    assert quality["missing_cells"] == 0
    assert quality["duplicate_profiles_excluding_id"] == 35
    assert quality["feature_count"] == 67
    assert quality["monthly_rows"] == 180000


def test_current_server_routes_include_build_quality_and_campaign_archives():
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from urllib.request import urlopen
    import json
    from src.web.app import Handler
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        version = json.loads(urlopen(base + "/api/uci/version").read())
        html = urlopen(base + "/uci/").read().decode("utf-8")
        quality = json.loads(urlopen(base + "/api/uci/quality").read())
        week = json.loads(urlopen(base + "/api/uci/experiments?week=9").read())
        assert version["build"] == "amethyst-luxe-2026-12-22"
        assert f'data-ui-build="{version["build"]}"' in html
        assert quality["rows"] == 30000
        assert week["week"] == 9 and len(week["rows"]) == 5
    finally:
        server.shutdown()
        server.server_close()
