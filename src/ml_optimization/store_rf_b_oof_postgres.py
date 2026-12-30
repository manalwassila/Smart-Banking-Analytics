"""Idempotently persist only measured nested grouped OOF RF-B outputs."""
import hashlib,json
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine,text
from dotenv import load_dotenv
import os
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'reports/week8/uci_taiwan/rf_b_calibration'; CAND=ROOT/'models/uci_taiwan/final_candidate'
def main():
 load_dotenv(ROOT/'.env'); url=os.getenv('DATABASE_URL')
 if not url: raise RuntimeError('DATABASE_URL missing')
 summary=pd.read_json(OUT/'summary.json'); pred=pd.read_csv(OUT/'oof_predictions.csv')
 fold_metrics=pd.read_csv(OUT/'fold_metrics.csv'); shap=pd.read_csv(OUT/'shap_global_raw.csv')
 manifest=json.loads((CAND/'manifest.json').read_text(encoding='utf-8'))
 source_hash=json.loads((ROOT/'data/processed/uci_taiwan/quality_report.json').read_text())['source_sha256']
 keys={'raw':'uci-rf-b-nested-oof-raw','sigmoid':'uci-rf-b-nested-oof-sigmoid','isotonic':'uci-rf-b-nested-oof-isotonic'}
 hashes={'raw':hashlib.sha256((ROOT/'models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib').read_bytes()).hexdigest(),
         'sigmoid':hashlib.sha256((ROOT/'models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib').read_bytes()).hexdigest(),
         'isotonic':hashlib.sha256((ROOT/'models/uci_taiwan/advanced/uci_taiwan_grouped_cv_winner.joblib').read_bytes()).hexdigest()}
 engine=create_engine(url,pool_pre_ping=True,connect_args={'connect_timeout':6})
 try:
  with engine.begin() as c:
   c.execute(text('CREATE UNIQUE INDEX IF NOT EXISTS uq_uci_metric_model_partition ON uci_taiwan.metrics(model_key,partition_name)'))
   for method,key in keys.items():
    payload=manifest.copy(); payload.update({'evaluation_method':method,'persisted_output':'nested grouped OOF predictions','source_sha256':source_hash,'note':'Per-fold fitted calibrator (where applicable); this registry entry is for evaluation traceability, not a deployed fit'})
    c.execute(text('''INSERT INTO uci_taiwan.model_registry(model_key,artifact_sha256,manifest) VALUES(:k,:h,CAST(:m AS jsonb))
      ON CONFLICT(model_key) DO UPDATE SET artifact_sha256=EXCLUDED.artifact_sha256,manifest=EXCLUDED.manifest'''),{'k':key,'h':hashes[method],'m':json.dumps(payload)})
    met=summary.loc[summary.method==method].iloc[0].to_dict(); met={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in met.items()}
    c.execute(text('''INSERT INTO uci_taiwan.metrics(model_key,partition_name,metrics) VALUES(:k,'nested_grouped_oof',CAST(:m AS jsonb))
      ON CONFLICT(model_key,partition_name) DO UPDATE SET metrics=EXCLUDED.metrics,created_at=now()'''),{'k':key,'m':json.dumps(met,default=str)})
    for _,fr in fold_metrics[fold_metrics.method==method].iterrows():
     fold_payload={k:(v.item() if hasattr(v,'item') else v) for k,v in fr.to_dict().items()}
     for json_key in ('confusion_matrix','threshold_0_5_metrics'):
      if isinstance(fold_payload.get(json_key),str):fold_payload[json_key]=json.loads(fold_payload[json_key])
     part_name=f"nested_fold_{int(fr['fold'])}"
     c.execute(text('''INSERT INTO uci_taiwan.metrics(model_key,partition_name,metrics) VALUES(:k,:p,CAST(:m AS jsonb))
       ON CONFLICT(model_key,partition_name) DO UPDATE SET metrics=EXCLUDED.metrics,created_at=now()'''),
       {'k':key,'p':part_name,'m':json.dumps(fold_payload,default=str)})
    part=pred[pred.method==method]
    rows=[{'id':int(r.ID),'model':key,'p':float(r.probability),'cls':int(r.probability>=r.threshold),'context':'oof_nested_grouped_v1','fold':int(r.fold)} for r in part.itertuples()]
    for i in range(0,len(rows),1000):
     batch=rows[i:i+1000]
     c.execute(text('''INSERT INTO uci_taiwan.predictions(id,model_key,probability_default,predicted_default,context,evaluation_fold)
       VALUES(:id,:model,:p,:cls,:context,:fold) ON CONFLICT(id,model_key,context) DO UPDATE SET evaluation_fold=EXCLUDED.evaluation_fold'''),batch)
    count=c.execute(text('select count(*) from uci_taiwan.predictions where model_key=:k and context=:c'),{'k':key,'c':'oof_nested_grouped_v1'}).scalar_one()
    if count!=24000: raise ValueError(f'{key} expected 24000 OOF rows, found {count}')
   view=c.execute(text('select count(*) from uci_taiwan.v_model_performance')).scalar_one()
   errors=c.execute(text("select count(*) from uci_taiwan.v_prediction_errors where context='oof_nested_grouped_v1'")).scalar_one()
   for _,sr in shap.iterrows():
    c.execute(text('''INSERT INTO uci_taiwan.shap_importance(artifact_sha256,feature_name,mean_abs_shap,output_scope)
      VALUES(:h,:f,:v,'raw_rf_score') ON CONFLICT(artifact_sha256,feature_name) DO UPDATE SET mean_abs_shap=EXCLUDED.mean_abs_shap'''),
      {'h':hashes['raw'],'f':sr.transformed_feature,'v':float(sr.mean_abs_shap_raw_probability)})
   return {'registered_models':len(keys),'metrics_rows':c.execute(text("select count(*) from uci_taiwan.metrics where partition_name like 'nested_%'")).scalar_one(),'oof_predictions':len(keys)*24000,'error_groups':errors,'shap_features':len(shap)}
 finally: engine.dispose()
if __name__=='__main__': print(json.dumps(main(),indent=2))
