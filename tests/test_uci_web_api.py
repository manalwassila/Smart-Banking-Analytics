from src.web import uci_api
from types import SimpleNamespace
import json
from uuid import uuid4
import pytest


@pytest.fixture(scope="module")
def uci_database_available():
    """Keep integration assertions active while cleanly identifying an unavailable DB."""
    try:
        uci_api.get_db("select 1")
    except Exception as exc:
        pytest.skip(f"UCI API integration requires PostgreSQL: {type(exc).__name__}")


def test_history_records_are_json_serializable():
    analysis_id = uuid4()
    result = uci_api.records([SimpleNamespace(_mapping={"analysis_id": analysis_id})])
    assert result == [{"analysis_id": str(analysis_id)}]
    json.dumps(result)


def test_uci_postgres_dashboard_clients_and_model_metrics(uci_database_available):
    d=uci_api.dashboard()
    assert d['portfolio']['clients']==30000
    assert d['portfolio']['defaults']==6636
    clients=uci_api.clients(page=1,size=5)
    assert clients['total']==30000 and len(clients['items'])==5
    assert len(d['history'])==6
    assert len(uci_api.performance()['evaluations'])==3


def test_uci_candidate_loads_and_scores_existing_profile_with_shap(uci_database_available):
    detail=uci_api.client_detail(1)
    assert detail and len(detail['history'])==6
    features=uci_api.get_db('select feature_values from uci_taiwan.features where id=1')[0][0]
    source={k:features[k] for k in uci_api.service().features[:23]}
    result=uci_api.service().score(source,client_id=1,explain=True)
    assert 0<=result['probability_raw']<=1
    assert result['probability_calibrated'] is False
    assert result['calibration_method'] == 'raw'
    assert result['model_display_name'] == 'RF-B brut (probabilité non calibrée)'
    assert result['candidate_status'].endswith('non activé')
    assert result['predicted_default']==int(result['probability_raw']>=result['threshold'])
    assert result['explanation'] and result['explanation_output'].startswith('score brut')


@pytest.mark.parametrize('stored', [True, False])
def test_score_new_exposes_actual_persistence_status(monkeypatch, stored):
    class FakeService:
        def score(self, source, explain=True):
            return {'analysis_id': 'test-analysis', 'source': source}

    monkeypatch.setattr(uci_api, 'service', lambda: FakeService())
    monkeypatch.setattr(uci_api, 'persist_analysis', lambda result, source: {'stored': stored})
    result = uci_api.score_new({'source': {'LIMIT_BAL': 100000}})
    assert result['persistence'] == {'stored': stored}
