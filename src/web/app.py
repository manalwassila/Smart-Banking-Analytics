"""Dependency-light local HTTP API and static web application.

Run from the repository root with ``python -m src.web.app``. The server binds
to loopback only and never writes predictions to PostgreSQL or raw datasets.
"""
from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid
import os
from dotenv import load_dotenv

import joblib
import numpy as np
import pandas as pd

from src.ml.prediction_service import CreditRiskService
from src.web.finance import DemoPolicy, calculate_finances
from src.web.storage import load_history, load_report, persist_analysis

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports" / "week5"
UCI_WEB_DIR = ROOT / "web" / "uci"
APP_BUILD = "amethyst-luxe-2026-12-22"
BASELINE_METRICS = ROOT / "reports" / "model_metrics.csv"
_lock = threading.Lock()
_cache: dict[str, Any] = {}
_reports: dict[str, dict] = {}


def _read_csv(name: str) -> pd.DataFrame:
    if name not in _cache:
        _cache[name] = pd.read_csv(DATA_DIR / f"{name}.csv")
    return _cache[name].copy()


def model_bundle() -> dict:
    if "models" not in _cache:
        final_service = CreditRiskService()
        optimized = {}
        for name in ("logistic_regression", "random_forest", "xgboost"):
            optimized[name] = joblib.load(ROOT / "models" / "week5" / f"{name}_optimized.joblib")
        _cache["models"] = {"final": final_service, "optimized": optimized}
    return _cache["models"]


def client_frame() -> pd.DataFrame:
    if "client_frame" not in _cache:
        clients = _read_csv("clients")
        financial = _read_csv("financial_profiles")
        applications = _read_csv("credit_applications")
        if applications["SK_ID_CURR"].duplicated().any():
            applications = applications.sort_values("APPLICATION_DATE").drop_duplicates("SK_ID_CURR", keep="last")
        result = clients.merge(financial, on="SK_ID_CURR", how="left", validate="one_to_one")
        result = result.merge(applications.drop(columns=["TARGET", "TARGET_LABEL"], errors="ignore"),
                              on="SK_ID_CURR", how="left", validate="one_to_one")
        _cache["client_frame"] = result
    return _cache["client_frame"].copy()


def _json_safe(value):
    if pd.isna(value): return None
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)): return value.isoformat()
    return value


def client_payload(row: pd.Series) -> dict:
    features = model_bundle()["final"].model.features
    forbidden = {"TARGET", "TARGET_LABEL", "SK_ID_CURR"}
    data = {k: _json_safe(v) for k, v in row.items() if k not in forbidden}
    return {"client_id": int(row["SK_ID_CURR"]),
            "features": {key: data.get(key) for key in features},
            "profile": {k: data.get(k) for k in ("AGE", "GENDER", "MARITAL_STATUS", "EMPLOYMENT_STATUS",
                "EMPLOYMENT_YEARS", "DEPENDENTS", "NUMBER_OF_CHILDREN", "CITY", "HOUSING_STATUS",
                "SAVINGS_MAD", "EXISTING_DEBT_MAD", "INTEREST_RATE_ANNUAL_PCT", "APPLICATION_DATE")}}


def validate_features(features: Any) -> dict:
    if not isinstance(features, dict): raise ValueError("features doit être un objet.")
    expected = model_bundle()["final"].model.features
    if set(features) != set(expected):
        raise ValueError(f"Les 12 variables attendues sont requises exactement; manquantes={sorted(set(expected)-set(features))}, supplémentaires={sorted(set(features)-set(expected))}.")
    forbidden = {"TARGET", "TARGET_LABEL", "SK_ID_CURR", "APPLICATION_DATE"} & set(features)
    if forbidden: raise ValueError(f"Variables interdites: {sorted(forbidden)}")
    categorical = {"CREDIT_TYPE", "INCOME_SOURCE"}
    clean = {}
    for key, value in features.items():
        if key in categorical:
            if value is None or not str(value).strip(): raise ValueError(f"{key} est requis.")
            clean[key] = str(value)
        else:
            try: number = float(value)
            except (TypeError, ValueError): raise ValueError(f"Valeur numérique invalide pour {key}.") from None
            # A negative average account balance represents an overdraft and is
            # present in the real synthetic input distribution used by training.
            if not math.isfinite(number) or (number < 0 and key != "AVG_ACCOUNT_BALANCE_MAD"):
                raise ValueError(f"{key} doit être finie et positive ou nulle (sauf le solde moyen, qui peut être négatif).")
            clean[key] = number
    if clean["AMOUNT_REQUESTED_MAD"] <= 0 or clean["CREDIT_TERM_MONTHS"] <= 0:
        raise ValueError("Montant et durée doivent être strictement positifs.")
    if int(clean["CREDIT_TERM_MONTHS"]) != clean["CREDIT_TERM_MONTHS"]:
        raise ValueError("La durée doit être exprimée en mois entiers.")
    return clean


def run_analysis(payload: dict) -> dict:
    features = validate_features(payload.get("features"))
    context = payload.get("financial_context") or {}
    if not isinstance(context, dict): raise ValueError("financial_context doit être un objet.")
    debt_cap = float(context.get("max_total_debt_ratio_pct", 35)) / 100.0
    if not math.isfinite(debt_cap) or not 0 < debt_cap <= 1:
        raise ValueError("Le plafond DTI de démonstration doit être entre 0 et 100 %.")
    explain = bool(payload.get("explain", True))
    bundle = model_bundle()
    frame = pd.DataFrame([features])
    model_results = []
    for name, artifact in bundle["optimized"].items():
        raw = artifact["pipeline"].predict_proba(frame)[:, 1]
        calibrated = artifact["calibrator"].transform(raw)
        probability = float(calibrated[0])
        threshold = float(artifact["threshold"])
        model_results.append({"model": name, "probability_default": probability,
            "probability_non_default": 1.0 - probability,
            "predicted_default": int(probability >= threshold), "threshold": threshold,
            "version": artifact.get("version"), "calibration": getattr(artifact["calibrator"], "method", "unknown")})
    final_result = bundle["final"].predict(features, explain=explain)
    final_result["model"] = bundle["final"].model.model_name
    final_result["version"] = bundle["final"].model.version
    final_result["probability_non_default"] = 1.0 - final_result["probability_default"]
    finance = calculate_finances(features, context, final_result["probability_default"],
                                 DemoPolicy(max_total_debt_ratio=debt_cap))
    return {"analysis_id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc).isoformat(),
        "client_id": payload.get("client_id"), "models": model_results, "final_model": final_result,
        "finance": finance,
        "notice": "Données synthétiques. Score expérimental d'aide à la décision humaine; les propositions ne sont pas des décisions bancaires.",
        "explanation_scope": "SHAP du modèle final uniquement; contributions non causales.",
        "demographics_used_for_scoring": False}


def dashboard_summary() -> dict:
    apps = _read_csv("credit_applications")
    clients = _read_csv("clients")
    scenarios = _read_csv("decision_scenarios")
    rates = pd.to_numeric(scenarios.get("DEMO_RISK_SCORE"), errors="coerce")
    if rates.dropna().max() > 1: rates = rates / 100.0
    dates = pd.to_datetime(apps["APPLICATION_DATE"], errors="coerce")
    monthly = apps.assign(month=dates.dt.to_period("M").astype(str)).groupby("month").size().reset_index(name="count").tail(12)
    scenario_counts = scenarios["RECOMMENDED_DECISION"].value_counts(dropna=False).to_dict()
    return {"synthetic": True, "clients": int(clients["SK_ID_CURR"].nunique()),
        "applications": int(apps["SK_ID_CURR"].nunique()),
        "requested_total_mad": float(apps["AMOUNT_REQUESTED_MAD"].sum()),
        "requested_average_mad": float(apps["AMOUNT_REQUESTED_MAD"].mean()),
        "observed_default_rate": float(apps["TARGET"].mean()),
        "scenario_rows": int(len(scenarios)),
        "scenario_labels": {str(k): int(v) for k,v in scenario_counts.items()},
        "scenario_average_score": float(rates.mean()) if rates.notna().any() else None,
        "monthly_applications": monthly.to_dict(orient="records"),
        "metrics_source": "reports/model_metrics.csv (validation week 4); reports/week5/model_selection_validation.csv (validation optimisée); rapports semaine 5 (test final consulté en semaine 4)."}


def model_metrics() -> dict:
    baseline = pd.read_csv(BASELINE_METRICS).replace({np.nan: None}).to_dict(orient="records")
    optimized = pd.read_csv(REPORT_DIR / "model_selection_validation.csv").replace({np.nan: None}).to_dict(orient="records")
    test = pd.read_csv(REPORT_DIR / "final_test_metrics.csv").replace({np.nan: None}).to_dict(orient="records")
    return {"week4_reference": baseline, "week5_validation": optimized, "week5_final_test": test,
        "warning": "Les partitions et seuils diffèrent selon les fichiers. Le test final concerne seulement la régression logistique finale et avait déjà été consulté en semaine 4; ce n'est pas une validation externe indépendante."}


def shap_global() -> list[dict]:
    return pd.read_csv(REPORT_DIR / "shap_global_importance.csv").to_dict(orient="records")


def repayments_summary() -> dict:
    repayments = _read_csv("repayments")
    dates = pd.to_datetime(repayments["PAYMENT_DATE"], errors="coerce")
    monthly = repayments.assign(month=dates.dt.to_period("M").astype(str)).groupby("month", dropna=False).agg(
        payments=("SK_ID_INSTALMENT", "count"), paid_mad=("AMOUNT_PAID_MAD", "sum")).reset_index().tail(24)
    return {"rows": int(len(repayments)), "paid_mad": float(repayments["AMOUNT_PAID_MAD"].sum()),
        "late_count": int(repayments["IS_LATE_PAYMENT"].fillna(0).astype(bool).sum()),
        "partial_count": int(repayments["IS_PARTIAL_PAYMENT"].fillna(0).astype(bool).sum()),
        "late_rate": float(repayments["IS_LATE_PAYMENT"].fillna(0).astype(bool).mean()),
        "monthly": monthly.replace({np.nan: None}).to_dict(orient="records"),
        "notice": "Historique synthétique observé après octroi; non utilisé dans les features de prédiction à l'octroi."}


class Handler(BaseHTTPRequestHandler):
    server_version = f"SmartBankingDemo/{APP_BUILD}"

    def _send(self, status: int, value: Any, content_type="application/json; charset=utf-8"):
        body = value if isinstance(value, bytes) else (json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") if content_type.startswith("application/json") else str(value).encode("utf-8"))
        self.send_response(status); self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body))); self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length > 1_000_000: raise ValueError("Requête trop volumineuse.")
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        path = urlparse(self.path)
        try:
            load_dotenv(ROOT / ".env")
            uci_enabled = os.getenv("UCI_DEMO_ENABLED", "0").strip().lower() in {"1","true","yes"}
            if path.path == "/uci" or path.path.startswith("/uci/"):
                if not uci_enabled: return self._send(404,{"error":"Parcours UCI désactivé par configuration."})
                if path.path.startswith('/uci/figures/'):
                    name=path.path.rsplit('/',1)[-1]
                    if name not in {'roc.png','precision_recall.png','calibration.png','shap_beeswarm_raw.png'}:return self._send(404,{"error":"Graphique UCI inconnu."})
                    image=UCI_WEB_DIR/'figures'/name
                    if not image.is_file():image=ROOT/'reports/week8/uci_taiwan/rf_b_calibration/figures'/name
                    if not image.is_file():return self._send(404,{"error":"Graphique indisponible."})
                    return self._send(200,image.read_bytes(),'image/png')
                asset = "index.html" if path.path in ("/uci","/uci/") else path.path.rsplit("/",1)[-1]
                types={"index.html":"text/html; charset=utf-8","app.js":"text/javascript; charset=utf-8","styles.css":"text/css; charset=utf-8"}
                if asset not in types:return self._send(404,{"error":"Ressource UCI inconnue."})
                payload=(UCI_WEB_DIR/asset).read_bytes()
                if asset=="index.html":payload=payload.replace(b"__APP_BUILD__",APP_BUILD.encode("ascii"))
                return self._send(200,payload,types[asset])
            if path.path.startswith("/api/uci/"):
                if not uci_enabled:return self._send(404,{"error":"API UCI désactivée par configuration."})
                from src.web import uci_api as api
                if path.path=="/api/uci/health":
                    from sqlalchemy import text
                    from src.ml.uci_taiwan_service import engine_from_env
                    api.service()  # verifies candidate SHA-256 and manifest before reporting healthy
                    e=engine_from_env()
                    try:
                        with e.connect() as c: c.execute(text('select 1 from uci_taiwan.clients limit 1'))
                    finally:e.dispose()
                    return self._send(200,{"status":"ok","dataset":"UCI Taiwan","active":False,"model_loaded":True})
                if path.path=="/api/uci/version":return self._send(200,{"build":APP_BUILD,"source":"working-tree","experiments_route":True})
                if path.path=="/api/uci/quality":
                    try:return self._send(200,api.quality_summary())
                    except FileNotFoundError as exc:return self._send(404,{"error":str(exc)})
                if path.path=="/api/uci/dashboard":return self._send(200,api.dashboard())
                if path.path=="/api/uci/clients":
                    q=parse_qs(path.query);return self._send(200,api.clients((q.get('q') or [''])[0],(q.get('page') or [1])[0],(q.get('size') or [25])[0],(q.get('default') or [None])[0],(q.get('sort') or ['id'])[0],(q.get('direction') or ['asc'])[0]))
                if path.path.startswith('/api/uci/clients/'):
                    cid=path.path.rsplit('/',1)[-1]
                    if path.path.endswith('/score'):
                        cid=path.path.split('/')[-2]; result=api.score_client(cid,True);return self._send(200,result) if result else self._send(404,{"error":"Client introuvable."})
                    result=api.client_detail(cid);return self._send(200,result) if result else self._send(404,{"error":"Client introuvable."})
                if path.path=="/api/uci/shap/global":return self._send(200,api.shap_global())
                if path.path=="/api/uci/performance":return self._send(200,api.performance())
                if path.path=="/api/uci/experiments":
                    try:return self._send(200,api.experiment_summary((parse_qs(path.query).get('week') or [''])[0]))
                    except (ValueError,FileNotFoundError) as exc:return self._send(400,{"error":str(exc)})
                if path.path=="/api/uci/errors":return self._send(200,api.errors())
                if path.path=="/api/uci/history":return self._send(200,{"items":api.analysis_history()})
                if path.path.startswith('/api/uci/history/'):
                    result=api.analysis_detail(path.path.rsplit('/',1)[-1]);return self._send(200,result) if result else self._send(404,{"error":"Analyse introuvable."})
            if path.path in ("/", "/index.html"):
                return self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path.path == "/app.js": return self._send(200, (WEB_DIR / "app.js").read_bytes(), "text/javascript; charset=utf-8")
            if path.path == "/styles.css": return self._send(200, (WEB_DIR / "styles.css").read_bytes(), "text/css; charset=utf-8")
            if path.path == "/api/health":
                bundle = model_bundle()
                history_status = load_history(limit=1)
                return self._send(200, {"status":"ok", "postgresql_storage": history_status["status"],
                    "loaded_models": sorted(bundle["optimized"].keys()),
                    "final_model": bundle["final"].model.model_name,
                    "shap_background_exists": bundle["final"].background_path.is_file()})
            if path.path == "/api/dashboard": return self._send(200, dashboard_summary())
            if path.path == "/api/models": return self._send(200, model_metrics())
            if path.path == "/api/options":
                applications = _read_csv("credit_applications")
                profiles = _read_csv("financial_profiles")
                return self._send(200, {"credit_types": sorted(applications["CREDIT_TYPE"].dropna().astype(str).unique().tolist()),
                    "income_sources": sorted(profiles["INCOME_SOURCE"].dropna().astype(str).unique().tolist())})
            if path.path == "/api/shap/global": return self._send(200, shap_global())
            if path.path == "/api/repayments": return self._send(200, repayments_summary())
            if path.path == "/api/history":
                history = load_history()
                if history["persistent"]:
                    reports_by_id = {item["analysis_id"]: item for item in history["reports"]}
                    reports_by_id.update(_reports)
                    history["reports"] = sorted(reports_by_id.values(), key=lambda item: item["created_at"], reverse=True)[:100]
                else:
                    history["reports"] = sorted(_reports.values(), key=lambda item: item["created_at"], reverse=True)
                    history["session_only"] = True
                return self._send(200, history)
            if path.path == "/api/clients":
                params = parse_qs(path.query); query = (params.get("q") or [""])[0].strip().lower()
                data = client_frame()
                if query:
                    mask = data["SK_ID_CURR"].astype(str).str.contains(query, regex=False)
                    if len(query) >= 2:
                        for col in ("CITY", "EMPLOYMENT_STATUS", "CREDIT_TYPE"):
                            if col in data: mask |= data[col].astype("string").str.lower().str.contains(query, regex=False, na=False)
                    data = data.loc[mask]
                values = [client_payload(row) for _, row in data.head(25).iterrows()]
                return self._send(200, {"clients": values, "total_returned": len(values), "limit":25, "target_excluded":True})
            if path.path.startswith("/api/reports/"):
                key = path.path.rsplit("/",1)[-1]
                report = _reports.get(key) or load_report(key)
                return self._send(200, report) if report else self._send(404,{"error":"Rapport absent de l'historique."})
            return self._send(404, {"error":"Route inconnue."})
        except Exception as exc:
            return self._send(500, {"error": "Échec de lecture", "type": type(exc).__name__})

    def do_POST(self):
        path=urlparse(self.path).path
        load_dotenv(ROOT / ".env")
        if path.startswith('/api/uci/'):
            if os.getenv('UCI_DEMO_ENABLED','0').strip().lower() not in {'1','true','yes'}:return self._send(404,{"error":"Parcours UCI désactivé par configuration."})
            if path!='/api/uci/score':return self._send(404,{"error":"Route inconnue."})
            try:
                from src.web.uci_api import score_new
                return self._send(200,score_new(self._body()))
            except (ValueError,KeyError,TypeError) as exc:return self._send(422,{"error":str(exc)})
            except Exception as exc:return self._send(500,{"error":"Scoring UCI indisponible","type":type(exc).__name__})
        if urlparse(self.path).path not in ("/api/analyze", "/api/scenarios"):
            return self._send(404, {"error":"Route inconnue."})
        try:
            payload = self._body()
            result = run_analysis(payload)
            analysis_type = "scenario" if urlparse(self.path).path == "/api/scenarios" else "analysis"
            result["persistence"] = persist_analysis(result, analysis_type)
            with _lock: _reports[result["analysis_id"]] = result
            return self._send(200, result)
        except (ValueError, KeyError, TypeError) as exc:
            return self._send(422, {"error": str(exc)})
        except Exception as exc:
            # Keep file paths, row contents, model internals and secrets out of the response.
            return self._send(500, {"error":"Analyse indisponible", "type":type(exc).__name__})

    def log_message(self, fmt, *args):
        # Do not log IDs, query strings, submitted features, or model outputs.
        return


def main():
    host = os.getenv("SMART_BANKING_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.getenv("SMART_BANKING_PORT", "8000"))
    except ValueError as exc:
        raise SystemExit("SMART_BANKING_PORT doit être un entier.") from exc
    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        raise SystemExit(f"Impossible de démarrer Smart Banking Analytics sur {host}:{port}. Un autre serveur peut déjà occuper ce port. Arrêtez l’ancienne instance ou lancez avec SMART_BANKING_PORT=8001.") from exc
    print(f"Smart Banking Analytics · build {APP_BUILD} · http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__": main()
