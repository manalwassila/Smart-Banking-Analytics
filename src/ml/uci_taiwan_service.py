"""Isolated inference service for the non-active UCI Taiwan demonstration."""
from __future__ import annotations
import hashlib,json,uuid
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
import joblib,numpy as np,pandas as pd
from sqlalchemy import create_engine,text
from dotenv import load_dotenv
from src.data_pipeline.uci_taiwan_etl import ROOT,RAW,engineer,artifact_feature_order

ART=ROOT/'models/uci_taiwan/final_candidate/uci_rf_b_calibrated_candidate.joblib'
MAN=ROOT/'models/uci_taiwan/final_candidate/manifest.json'
class UCICreditRiskService:
 def __init__(self):
  manifest=json.loads(MAN.read_text(encoding='utf-8')); actual=hashlib.sha256(ART.read_bytes()).hexdigest()
  if actual!=manifest.get('artifact_sha256'): raise RuntimeError('UCI candidate checksum mismatch')
  self.bundle=joblib.load(ART); self.manifest=manifest; self.features=artifact_feature_order()
  if self.bundle.get('features')!=self.features or len(self.features)!=67: raise RuntimeError('UCI feature contract mismatch')
  self.artifact_sha256=actual
 def source_frame(self,source:dict[str,Any])->pd.DataFrame:
  if not isinstance(source,dict): raise ValueError('source doit être un objet JSON')
  required=set(RAW); got=set(source)
  if got!=required: raise ValueError(f'Variables source incorrectes; manquantes={sorted(required-got)}, supplémentaires={sorted(got-required)}')
  row={}
  for key,value in source.items():
   try: number=float(value)
   except (TypeError,ValueError): raise ValueError(f'{key} doit être numérique')
   if not np.isfinite(number): raise ValueError(f'{key} doit être fini')
   row[key]=number
  if row['LIMIT_BAL']<=0: raise ValueError('LIMIT_BAL doit être positif')
  if row['AGE']<18 or row['AGE']>100: raise ValueError('AGE doit être compris entre 18 et 100')
  for col in ('SEX','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'):
   if not row[col].is_integer(): raise ValueError(f'{col} doit être un code entier')
  return pd.DataFrame([row],columns=RAW)
 def score(self,source,client_id=None,explain=False):
  raw=self.source_frame(source); x=engineer(raw).loc[:,self.features]
  p=float(self.bundle['pipeline'].predict_proba(x)[0,1]); threshold=float(self.bundle['threshold'])
  result={'analysis_id':str(uuid.uuid4()),'created_at':datetime.now(timezone.utc).isoformat(),'dataset':'UCI Default of Credit Card Clients','client_id':int(client_id) if client_id is not None else None,'probability_raw':p,'probability_calibrated':False,'calibration_method':'raw','threshold':threshold,'predicted_default':int(p>=threshold),'risk_level':'risque indicatif élevé' if p>=threshold else 'sous le seuil candidat','model_key':'uci-rf-b-calibrated-candidate','model_display_name':'RF-B brut (probabilité non calibrée)','candidate_status':'Candidat de référence UCI expérimental, non activé','artifact_sha256':self.artifact_sha256,'decision_notice':'RF-B brut, probabilité non calibrée. Candidat de référence expérimental non activé. Ni décision d’octroi ni validation bancaire. Seuil exploratoire.'}
  if explain:
   import shap
   pipe=self.bundle['pipeline']; prep=pipe.named_steps['prep']; clf=pipe.named_steps['clf']; matrix=prep.transform(x)
   explainer=shap.TreeExplainer(clf); vals=explainer.shap_values(matrix)
   if isinstance(vals,list): vals=vals[1]
   elif getattr(vals,'ndim',0)==3: vals=vals[:,:,1]
   names=prep.get_feature_names_out(); rowvals=np.asarray(vals).reshape(-1)
   result['explanation']=[{'feature':str(n),'contribution':float(v)} for n,v in sorted(zip(names,rowvals),key=lambda z:abs(z[1]),reverse=True)[:15]]
   result['explanation_output']='score brut du Random Forest; non causal, non calibré'
  return result

def engine_from_env():
 load_dotenv(ROOT/'.env'); import os
 url=os.getenv('DATABASE_URL')
 if not url: raise RuntimeError('PostgreSQL non configuré')
 return create_engine(url,pool_pre_ping=True,connect_args={'connect_timeout':4})

def get_db(sql,params=None):
 e=engine_from_env()
 try:
  with e.connect() as c:return c.execute(text(sql),params or {}).all()
 finally:e.dispose()
def persist_analysis(result,source_payload):
 e=engine_from_env()
 try:
  with e.begin() as c:c.execute(text('''INSERT INTO uci_taiwan.app_analyses(analysis_id,client_id,model_key,probability_default,predicted_default,threshold,source_payload,result_payload)
   VALUES(CAST(:id AS uuid),:cid,:model,:p,:pred,:th,CAST(:src AS jsonb),CAST(:res AS jsonb))'''),{'id':result['analysis_id'],'cid':result['client_id'],'model':result['model_key'],'p':result['probability_raw'],'pred':result['predicted_default'],'th':result['threshold'],'src':json.dumps(source_payload),'res':json.dumps(result,ensure_ascii=False)})
  return {'stored':True}
 finally:e.dispose()
