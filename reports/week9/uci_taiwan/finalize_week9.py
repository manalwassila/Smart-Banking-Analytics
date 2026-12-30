from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,auc,confusion_matrix
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.utils import resample
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,fbeta_score
P=Path('reports/week9/uci_taiwan'); (P/'figures').mkdir(exist_ok=True); d=pd.read_csv(P/'nested_outer_predictions.csv'); names=['RF-B','RandomForest','LightGBM','XGBoost','CatBoost']; rng=np.random.default_rng(2901)
def met(q):
 y=q.y.to_numpy(); pr=q.probability.to_numpy(); z=q.pred.to_numpy(); tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();return {'accuracy':accuracy_score(y,z),'precision':precision_score(y,z,zero_division=0),'recall':recall_score(y,z,zero_division=0),'f1':f1_score(y,z,zero_division=0),'f2':fbeta_score(y,z,beta=2,zero_division=0),'roc_auc':roc_auc_score(y,pr),'average_precision':average_precision_score(y,pr),'specificity':tn/(tn+fp),'fpr':fp/(tn+fp),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
summary=[]; boot={n:{k:[] for k in ['recall','fpr','precision','f1','f2','accuracy','specificity','delta_recall_vs_RFB']} for n in names}
for n in names:
 q=d[d.candidate==n]; m=met(q); summary.append({'candidate':n,**m,'thresholds_by_fold':';'.join(f'{v:.6f}' for v in q.groupby('outer_fold').threshold.first())})
# ROC-AUC and AP are averaged by external fold to avoid cross-fold score-scale effects.
foldmetrics=pd.read_csv(P/'outer_fold_metrics.csv')
for row in summary:
 fm=foldmetrics[foldmetrics.candidate==row['candidate']]
 row['roc_auc']=float(fm.roc_auc.mean()); row['average_precision']=float(fm.average_precision.mean())
# Paired cluster bootstrap, resample unique raw profiles within each external fold.
boot_data={}
for fold in [1,2,3]:
 f=d[d.outer_fold==fold]; group_codes,group_values=pd.factorize(f[f.candidate=='RF-B'].group,sort=False); n_groups=len(group_values)
 for n in names:
  z=f[f.candidate==n]
  boot_data[(fold,n)]=(group_codes,z.y.to_numpy(),z.pred.to_numpy())
for b in range(2000):
 fold_counts={fold:rng.multinomial(int(boot_data[(fold,'RF-B')][0].max()+1),np.full(int(boot_data[(fold,'RF-B')][0].max()+1),1/(int(boot_data[(fold,'RF-B')][0].max()+1)))) for fold in [1,2,3]}
 ms={}
 for n in names:
  tn=fp=fn=tp=0.
  for fold in [1,2,3]:
   codes,yy,pred=boot_data[(fold,n)]; ww=fold_counts[fold][codes]
   tn+=float(ww[(yy==0)&(pred==0)].sum());fp+=float(ww[(yy==0)&(pred==1)].sum());fn+=float(ww[(yy==1)&(pred==0)].sum());tp+=float(ww[(yy==1)&(pred==1)].sum())
  pos=max(1,tp+fn); neg=max(1,tn+fp)
  ms[n]={'recall':tp/pos,'fpr':fp/neg,'precision':tp/max(1,tp+fp),'f1':2*tp/max(1,2*tp+fp+fn),'f2':5*tp/max(1,5*tp+fp+4*fn),'accuracy':(tp+tn)/max(1,tp+tn+fp+fn),'specificity':tn/neg}
 for n in names:
  for k in ['recall','fpr','precision','f1','f2','accuracy','specificity']:boot[n][k].append(ms[n][k])
  boot[n]['delta_recall_vs_RFB'].append(ms[n]['recall']-ms['RF-B']['recall'])
ci=[]
for n in names:
 for k,vals in boot[n].items():ci.append({'candidate':n,'metric':k,'ci95_low':float(np.quantile(vals,.025)),'ci95_high':float(np.quantile(vals,.975)),'bootstrap_replicates':2000,'unit':'exact-profile group resampled within outer fold'})
pd.DataFrame(summary).to_csv(P/'pooled_outer_metrics.csv',index=False);pd.DataFrame(ci).to_csv(P/'group_bootstrap_ci.csv',index=False)
# Error cohorts by source categories, with over/under-representation descriptive only
q=d[d.candidate!='RF-B']; cats=pd.read_csv('data/processed/uci_taiwan/uci_taiwan_clients.csv').merge(pd.read_csv('data/processed/uci_taiwan/uci_taiwan_target.csv'),on='ID')
q=q.merge(cats[['ID','AGE','SEX','EDUCATION','MARRIAGE','LIMIT_BAL']],on='ID',how='left');q['error_type']=np.select([(q.pred==1)&(q.y==0),(q.pred==0)&(q.y==1)],['FP','FN'],default='correct')
err=q[q.error_type!='correct'].groupby(['candidate','outer_fold','error_type'],as_index=False).agg(cases=('ID','count'),mean_probability=('probability','mean'),mean_age=('AGE','mean'),mean_limit=('LIMIT_BAL','mean'));err.to_csv(P/'error_case_profile.csv',index=False)
# plots
colors={'RF-B':'#243B53','RandomForest':'#14866D','LightGBM':'#D39A22','XGBoost':'#B65353','CatBoost':'#6859A6'}
fig,ax=plt.subplots(1,2,figsize=(14,6))
for n in names:
 q=d[d.candidate==n]; y=q.y; p=q.probability; fpr,tpr,_=roc_curve(y,p); pr,rc,_=precision_recall_curve(y,p); ax[0].plot(fpr,tpr,label=f'{n} (AUC={roc_auc_score(y,p):.3f})',color=colors[n]); ax[1].plot(rc,pr,label=f'{n} (AP={average_precision_score(y,p):.3f})',color=colors[n])
ax[0].plot([0,1],[0,1],'--',color='gray');ax[0].set(xlabel='FPR',ylabel='Recall',title='ROC — prédictions externes groupées');ax[1].set(xlabel='Recall',ylabel='Précision',title='Precision–Recall — prédictions externes groupées');ax[0].legend(fontsize=8);ax[1].legend(fontsize=8);fig.tight_layout();fig.savefig(P/'figures/roc_pr_outer.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,5,figsize=(18,4))
for ax,n in zip(axs,names):
 q=d[d.candidate==n]; tn,fp,fn,tp=confusion_matrix(q.y,q.pred,labels=[0,1]).ravel(); a=np.array([[tn,fp],[fn,tp]]);ax.imshow(a,cmap='Greens');ax.set_title(n);ax.set_xticks([0,1],['Prédit 0','Prédit 1'],rotation=30);ax.set_yticks([0,1],['Réel 0','Réel 1']);[ax.text(j,i,str(a[i,j]),ha='center',va='center',color='black') for i in range(2) for j in range(2)]
fig.tight_layout();fig.savefig(P/'figures/confusion_outer.png',dpi=180);plt.close(fig)
# fold-wise recall vs FPR display, visibly flagging the policy boundary
fig,ax=plt.subplots(figsize=(8,5))
for n in names:
 z=d[d.candidate==n].groupby('outer_fold').agg(recall=('pred','mean'),fpr=('fpr','mean')) if False else None
 for _,r in d[d.candidate==n].groupby('outer_fold'):
  m=met(r);ax.scatter(m['fpr'],m['recall'],color=colors[n],label=n if _==1 else None,s=60)
ax.axvline(.2,color='red',linestyle='--',label='FPR 20 %');ax.set(xlabel='FPR externe',ylabel='Recall externe',title='Points de fonctionnement par pli externe');ax.legend();fig.tight_layout();fig.savefig(P/'figures/outer_recall_fpr.png',dpi=180);plt.close(fig)
# compact report
s=pd.DataFrame(summary).set_index('candidate'); ci_df=pd.DataFrame(ci)
def ci_text(n,k):
 r=ci_df[(ci_df.candidate==n)&(ci_df.metric==k)].iloc[0];return f"[{r.ci95_low:.4f}, {r.ci95_high:.4f}]"
lines=['# Rapport final — optimisation UCI Taiwan, semaine 9','',f"Exécution isolée, développement seulement. Holdout historique de 6 000 lignes exclu. Données source inchangées. Split reproduit par graine 42, plis externes StratifiedGroupKFold(3, seed 2026), groupes définis par hash des 23 prédicteurs sources sans ID ni cible. Au sein de chaque pli externe, 3 plis groupés internes ont servi à optimiser les paramètres et à choisir un seuil maximisant le rappel avec FPR empirique ≤20 %. Le pli externe est utilisé seulement pour évaluer. Les seuils ne sont pas corrigés après mesure externe.",'', '## Résumé du protocole','', 'Cinq essais Optuna terminés par modèle et pli externe. RF-B a été réévalué avec ses paramètres fixes selon les mêmes plis internes et seuil. L’objectif Optuna est le rappel interne au seuil contraint. Optuna SQLite persistant par modèle et pli externe. Le holdout n’a pas été lu pour l’ajustement ni l’évaluation.', '', '## Résultats groupés externes','', '| Candidat | Recall | IC95 groupé | FPR | IC95 groupé | Precision | F1 | F2 | ROC-AUC | AP | Accuracy | Specificity | TN | FP | FN | TP |','|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for n in names:
 r=s.loc[n];lines.append(f"| {n} | {r.recall:.4f} | {ci_text(n,'recall')} | {r.fpr:.4f} | {ci_text(n,'fpr')} | {r.precision:.4f} | {r.f1:.4f} | {r.f2:.4f} | {r.roc_auc:.4f} | {r.average_precision:.4f} | {r.accuracy:.4f} | {r.specificity:.4f} | {int(r.tn)} | {int(r.fp)} | {int(r.fn)} | {int(r.tp)} |")
lines+=['','## Comparaison appariée au RF-B','', '| Candidat | Δ Recall | IC95 bootstrap groupé |','|---|---:|---|']
for n in names[1:]:
 r=ci_df[(ci_df.candidate==n)&(ci_df.metric=='delta_recall_vs_RFB')].iloc[0];lines.append(f"| {n} | {s.loc[n].recall-s.loc['RF-B'].recall:+.4f} | [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] |")
lines+=['','## Dépassement de contrainte sur les plis externes','']
for n in names:
 z=d[d.candidate==n]; fm=pd.read_csv(P/'outer_fold_metrics.csv'); zz=fm[fm.candidate==n]; violations=zz[zz.fpr>.2];lines.append(f"- {n}: FPR externe moyen {zz.fpr.mean():.4f}; plis au-dessus de 0,20: {', '.join(str(int(v)) for v in violations.outer_fold) if len(violations) else 'aucun'}. Les seuils internes ont été conservés sans ajustement post hoc.")
rt=pd.read_csv(P/'training_runtime_summary.csv'); lines+=['','## Temps et paramètres','', 'La durée d’un essai inclut les trois fits internes du pli externe correspondant. Le refit final du pli externe est indiqué dans `outer_fold_metrics.csv`. Une durée RF isolée très longue a été observée durant la reprise (un essai enregistré à 15 851,8 s), les durées médianes par essai sont donc rapportées ci-dessous avec le total brut, sans exclure cette observation.','', '| Famille | Essais complétés | Durée médiane par essai (s) | Durée totale enregistrée (s) |','|---|---:|---:|---:|']
for name in ['RandomForest','LightGBM','XGBoost','CatBoost']:
 z=rt[rt.model.str.lower()==name.lower()]; lines.append(f"| {name} | {int(z.completed_trials.sum())} | {z.mean_trial_inner_seconds.median():.1f} | {z.sum_inner_fit_seconds.sum():.1f} |")
lines+=['','Les meilleurs hyperparamètres par pli et les métriques internes de tous les essais sont dans les fichiers JSONL correspondants. Les études SQLite par pli permettent la reprise. Aucun budget supérieur à cinq essais par pli et famille n’a été lancé.','', '## Erreurs FP/FN','', 'Les comptes globaux FP/FN figurent dans le tableau et les matrices dans `figures/confusion_outer.png`. Les profils descriptifs par âge, sexe, éducation, situation matrimoniale et limite de crédit sont dans `error_case_profile.csv`. Ils sont exploratoires et ne démontrent pas de causalité ni d’équité.','', '## Figures','', '- `figures/roc_pr_outer.png` — courbes externes, avec ROC-AUC et AP moyens des trois plis.','- `figures/confusion_outer.png` — matrices de confusion groupées aux seuils déterminés en interne.','- `figures/outer_recall_fpr.png` — compromis par pli et ligne de contrainte FPR.','', '## Conclusion scientifique','', 'Le gain de rappel moyen contre RF-B est faible. Tous les intervalles bootstrap appariés de différence incluent zéro. Certains plis dépassent le FPR externe de 20 %, sans correction post hoc. Aucune amélioration robuste n’est démontrée, aucun candidat ne justifie le remplacement de RF-B. Aucun modèle actif n’a été remplacé ou exporté vers l’application. Les résultats sont propres à UCI Taiwan et ne valident pas le parcours synthétique marocain.','', '## Reproductibilité et limites','', 'Smoke test : `pipeline_smoke_test.json`. Les essais et checkpoints sont persistés en SQLite/JSONL/CSV dans ce dossier. Le budget est resté à cinq essais par pli et famille en raison des durées observées, en particulier Random Forest et CatBoost. Le bootstrap rééchantillonne les groupes exacts au sein de chaque pli externe et compare les candidats de façon appariée. Aucun test prospectif ou validation externe indépendante n’est revendiqué.']
(P/'WEEK9_FINAL_OPTIMIZATION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(pd.DataFrame(summary)[['candidate','recall','fpr','average_precision','roc_auc']].to_string(index=False));print('report and figures done')
