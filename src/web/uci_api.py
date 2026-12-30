"""PostgreSQL-backed read/query layer for the isolated UCI demo."""
from __future__ import annotations
import json
from pathlib import Path
from decimal import Decimal
from datetime import date,datetime
from urllib.parse import parse_qs,urlparse
from uuid import UUID
import pandas as pd
from sqlalchemy import text
from src.ml.uci_taiwan_service import ROOT,get_db,UCICreditRiskService,persist_analysis

_service=None
def service():
 global _service
 if _service is None:_service=UCICreditRiskService()
 return _service
def records(rows):
 def clean(v):
  if isinstance(v,Decimal):return float(v)
  if isinstance(v,(date,datetime)):return v.isoformat()
  if isinstance(v,UUID):return str(v)
  return v
 return [{k:clean(v) for k,v in r._mapping.items()} for r in rows]
def dashboard():
 return {'portfolio':records(get_db('select * from uci_taiwan.v_portfolio'))[0],
  'defaults':records(get_db('select * from uci_taiwan.v_default_distribution order by default_next_month desc')),
  'limits':records(get_db('select * from uci_taiwan.v_credit_limit_profile order by default_next_month desc')),
  'monthly':records(get_db('select * from uci_taiwan.v_payment_financials order by period_label,default_next_month')),
  'history':records(get_db('select * from uci_taiwan.v_monthly_payment_history order by month_index')),
  'age_segments':records(get_db('''
   SELECT b.age_band, b.age_band_label, count(*) AS clients,
          sum(o.default_next_month)::bigint AS defaults,
          avg(o.default_next_month::numeric) AS observed_default_rate
   FROM (
     SELECT id, width_bucket(age,18,80,6) AS age_band,
       CASE width_bucket(age,18,80,6)
         WHEN 1 THEN '18–28 ans' WHEN 2 THEN '29–38 ans'
         WHEN 3 THEN '39–48 ans' WHEN 4 THEN '49–59 ans'
         WHEN 5 THEN '60–69 ans' WHEN 6 THEN '70–79 ans'
         ELSE 'Âge hors des bornes' END AS age_band_label
     FROM uci_taiwan.clients
   ) b JOIN uci_taiwan.outcomes o USING(id)
   GROUP BY b.age_band,b.age_band_label ORDER BY b.age_band
  ''')),
  'limit_segments':records(get_db('''
   SELECT CASE WHEN c.limit_bal<=50000 THEN '≤ 50 000 TWD'
               WHEN c.limit_bal<=100000 THEN '50 001–100 000 TWD'
               WHEN c.limit_bal<=200000 THEN '100 001–200 000 TWD'
               WHEN c.limit_bal<=500000 THEN '200 001–500 000 TWD'
               ELSE '> 500 000 TWD' END AS credit_limit_band,
          CASE WHEN c.limit_bal<=50000 THEN 1 WHEN c.limit_bal<=100000 THEN 2
               WHEN c.limit_bal<=200000 THEN 3 WHEN c.limit_bal<=500000 THEN 4 ELSE 5 END AS band_order,
          count(*) AS clients
   FROM uci_taiwan.clients c GROUP BY credit_limit_band,band_order ORDER BY band_order
  ''')),
  'payment_status':records(get_db('''
   SELECT payment_status,count(*) AS observations
   FROM uci_taiwan.monthly_history GROUP BY payment_status ORDER BY payment_status
  '''))}
def clients(q='',page=1,size=25,default=None,sort='id',direction='asc'):
 allowed={'id':'c.id','age':'c.age','limit_bal':'c.limit_bal','default':'o.default_next_month'}
 if sort not in allowed:sort='id'
 if direction not in {'asc','desc'}:direction='asc'
 page=max(1,int(page));size=min(100,max(1,int(size))); offset=(page-1)*size
 where=['1=1'];params={'limit':size,'offset':offset}
 if q:
  try:params['q']=int(q);where.append('c.id=:q')
  except ValueError: raise ValueError('La recherche UCI accepte un identifiant numérique.')
 if default in ('0','1'):params['d']=int(default);where.append('o.default_next_month=:d')
 clause=' AND '.join(where)
 total=get_db(f'select count(*) from uci_taiwan.clients c join uci_taiwan.outcomes o using(id) where {clause}',params)[0][0]
 rows=get_db(f'''select c.id,c.age,c.limit_bal,c.sex,c.education,c.marriage,o.default_next_month
   from uci_taiwan.clients c join uci_taiwan.outcomes o using(id) where {clause}
   order by {allowed[sort]} {direction} limit :limit offset :offset''',params)
 return {'items':records(rows),'total':total,'page':page,'page_size':size}
def client_detail(cid):
 a=records(get_db('select c.*,o.default_next_month from uci_taiwan.clients c join uci_taiwan.outcomes o using(id) where c.id=:id',{'id':int(cid)}))
 if not a:return None
 h=records(get_db('select month_index,period_label,payment_status,bill_amount,payment_amount from uci_taiwan.monthly_history where id=:id order by month_index',{'id':int(cid)}))
 return {'client':a[0],'history':h}
def score_client(cid,explain=True):
 with_values=get_db('select feature_values from uci_taiwan.features where id=:id',{'id':int(cid)})
 if not with_values: return None
 features=with_values[0][0]; raw={k:features[k] for k in service().features[:23]}
 result=service().score(raw,client_id=cid,explain=explain)
 result['persistence']=persist_analysis(result,raw)
 return result
def score_new(payload):
 raw=payload.get('source')
 result=service().score(raw,explain=True)
 result['persistence']=persist_analysis(result,raw)
 return result
def analysis_history(page=1,size=20):
 page=max(1,int(page));size=min(100,max(1,int(size)));off=(page-1)*size
 return records(get_db('select analysis_id,client_id,model_key,probability_default,predicted_default,threshold,created_at from uci_taiwan.app_analyses order by created_at desc limit :n offset :o',{'n':size,'o':off}))
def analysis_detail(aid):
 r=get_db('select result_payload from uci_taiwan.app_analyses where analysis_id=cast(:id as uuid)',{'id':aid})
 return r[0][0] if r else None

def quality_summary():
    """Read the ETL quality report generated from the unchanged UCI source."""
    path = ROOT / 'data/processed/uci_taiwan/quality_report.json'
    if not path.is_file():
        raise FileNotFoundError('Rapport de qualité ETL UCI indisponible.')
    source = json.loads(path.read_text(encoding='utf-8-sig'))
    return {
        'rows': int(source['rows']), 'columns': int(source['columns']),
        'id_unique': bool(source['id_unique']),
        'missing_cells': int(source['missing_cells']),
        'duplicate_profiles_excluding_id': int(source['duplicate_profiles_excluding_id']),
        'target_counts': {str(k): int(v) for k, v in source['target_counts'].items()},
        'feature_count': int(source['feature_count']),
        'monthly_rows': int(source.get('derived_rows', {}).get('uci_taiwan_monthly_history.csv', 0)),
        'source': str(source['source']).replace('\\', '/'),
    }

def experiment_summary(week):
    """Read one archived UCI experiment summary without touching PostgreSQL."""
    try:
        week = int(week)
    except (TypeError, ValueError):
        raise ValueError("La semaine doit être 8, 9 ou 10.")
    protocols = {
        8: ("reports/week8/uci_taiwan/rf_b_calibration/summary.json", "RF-B · calibration comparée · OOF imbriqué groupé sur le développement de 24 000 observations."),
        9: ("reports/week9/uci_taiwan/pooled_outer_metrics.csv", "Optimisation semaine 9 · plis externes groupés imbriqués, développement uniquement. Résultats agrégés sur les plis de cette campagne."),
        10: ("reports/week10/uci_taiwan/targeted_optimization/comparative_metrics.csv", "Optimisation ciblée semaine 10 · experts et modèles globaux évalués sous protocole imbriqué groupé sur le développement. Résultats propres à cette campagne."),
    }
    if week not in protocols:
        raise ValueError("La semaine doit être 8, 9 ou 10.")
    relative, protocol = protocols[week]
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"Résumé expérimental indisponible : {relative}")
    if week == 8:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = []
        for item in raw:
            cm = item.get("confusion_matrix") or [[None, None], [None, None]]
            rows.append({"candidate": f"RF-B · {item.get('method', 'méthode')}", "model": "RF-B", "accuracy": item.get("accuracy"), "precision": item.get("precision"), "recall": item.get("recall"), "f1": item.get("f1"), "f2": item.get("f2"), "roc_auc": item.get("roc_auc"), "average_precision": item.get("average_precision"), "fpr": item.get("fpr"), "tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1], "threshold": item.get("median_inner_threshold")})
    else:
        raw = pd.read_csv(path).where(pd.notna, None).to_dict(orient="records")
        rows = []
        for item in raw:
            rows.append({"candidate": item.get("candidate"), "model": item.get("model", item.get("candidate")), "accuracy": item.get("accuracy"), "precision": item.get("precision"), "recall": item.get("recall"), "f1": item.get("f1"), "f2": item.get("f2"), "roc_auc": item.get("roc_auc"), "average_precision": item.get("average_precision"), "fpr": item.get("fpr"), "tn": item.get("tn"), "fp": item.get("fp"), "fn": item.get("fn"), "tp": item.get("tp"), "outer_folds": item.get("outer_folds"), "fpr_over_20pct_folds": item.get("fpr_over_20pct_folds", item.get("fpr_over_20_pct_folds"))})
    return {"week": week, "protocol": protocol, "source": relative.replace('\\', '/'), "rows": rows}

def performance():
 rows=records(get_db("select model_key,partition_name,metrics,created_at from uci_taiwan.v_model_performance where partition_name='nested_grouped_oof' order by model_key"))
 folds=pd.read_csv(ROOT/'reports/week8/uci_taiwan/rf_b_calibration/fold_metrics.csv').to_dict(orient='records')
 return {'evaluations':rows,'folds':folds,'note':'Estimations out-of-fold de validation imbriquée groupée, calculées sur le développement. Le holdout antérieur a déjà été consulté et ne constitue pas un test indépendant.'}
def errors():return records(get_db("select * from uci_taiwan.v_prediction_errors where context='oof_nested_grouped_v1' order by model_key,default_next_month,predicted_default"))
def shap_global():
 p=ROOT/'reports/week8/uci_taiwan/rf_b_calibration/shap_global_raw.csv';return pd.read_csv(p).head(20).to_dict(orient='records')
