from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from PIL import Image, ImageOps, ImageDraw
root=Path.cwd(); out=root/'rapport_figures'; out.mkdir(exist_ok=True)
# branded palette
G='#123C32'; GOLD='#C9A646'; WHITE='#FFFFFF'; INK='#19312B'; PALE='#F5F7F4'
sns.set_theme(style='whitegrid',font='DejaVu Sans')
# SQL-derived ER diagram, two real schemas
fig,axs=plt.subplots(1,2,figsize=(19,12),facecolor=PALE); fig.suptitle('SMART BANKING ANALYTICS — SCHÉMAS RELATIONNELS DÉCLARÉS',fontsize=19,fontweight='bold',color=G,y=.985)
def box(ax,x,y,w,h,title,lines):
 ax.add_patch(plt.Rectangle((x,y-h),w,h,facecolor=WHITE,edgecolor=G,linewidth=1.8,zorder=3)); ax.add_patch(plt.Rectangle((x,y-.34),w,.34,facecolor=G,zorder=4)); ax.text(x+w/2,y-.17,title,ha='center',va='center',color=WHITE,fontweight='bold',fontsize=9,zorder=5); ax.text(x+.10,y-.43,'\n'.join(lines),ha='left',va='top',fontsize=7.3,color=INK,zorder=5,family='DejaVu Sans Mono')
def setup(ax,title):
 ax.set_xlim(0,10);ax.set_ylim(0,10);ax.axis('off');ax.set_title(title,color=G,fontweight='bold',fontsize=14,pad=12)
def link(ax,a,b,label='FK'):
 ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=G,lw=1.3,connectionstyle='arc3,rad=0.05'),zorder=1)
 ax.text((a[0]+b[0])/2,(a[1]+b[1])/2,label,color=G,fontsize=7,bbox=dict(facecolor=PALE,edgecolor='none',pad=1),zorder=6)
a=axs[0];setup(a,'Parcours synthétique — database/schema.sql')
box(a,3.5,9,3,1.25,'clients',['PK SK_ID_CURR','AGE, GENDER, …'])
box(a,.15,6.8,2.6,1.35,'financial_profiles',['PK/FK SK_ID_CURR','revenus, charges, ratios'])
box(a,3.65,6.8,2.7,1.35,'credit_applications',['PK/FK SK_ID_CURR','APPLICATION_DATE','TARGET'])
box(a,7.15,6.8,2.65,1.35,'assets',['PK/FK SK_ID_CURR','biens, hypothèque'])
box(a,.15,3.8,2.6,1.35,'insurance',['PK/FK SK_ID_CURR','couvertures'])
box(a,3.65,3.8,2.7,1.35,'decision_scenarios',['PK/FK SK_ID_CURR','décision proposée'])
box(a,7.15,3.8,2.65,1.35,'credit_history',['PK SK_ID_BUREAU','FK SK_ID_CURR'])
box(a,1.8,1.1,2.8,1.35,'repayments',['PK SK_ID_INSTALMENT','FK SK_ID_CURR'])
box(a,5.5,1.1,2.9,1.35,'bureau_monthly',['PK SK_ID_MONTH','FK SK_ID_CURR'])
for x in [1.45,5,8.45]:link(a,(5,7.75),(x,6.8))
for x in [1.45,5,8.45]:link(a,(5,7.75),(x,3.8))
link(a,(5,7.75),(3.2,2.45));link(a,(5,7.75),(6.9,2.45))
a.text(.2,.25,'Traits pleins = clés étrangères déclarées. Tables 1:0..1 et 1:N selon unicité des PK.',fontsize=7,color=INK)
a=axs[1];setup(a,'Parcours UCI Taiwan — database/uci_taiwan_schema.sql')
box(a,3.5,9,3,1.35,'uci_taiwan.clients',['PK id','limit_bal, sex, age, …'])
box(a,.25,6.7,2.8,1.4,'monthly_history',['PK (id, month_index)','FK id → clients.id'])
box(a,3.6,6.7,2.8,1.4,'outcomes',['PK/FK id','default_next_month'])
box(a,7,6.7,2.8,1.4,'features',['PK/FK id','feature_values JSONB','feature_count = 67'])
box(a,.25,3.6,2.8,1.4,'model_registry',['PK model_key','artifact_sha256, manifest'])
box(a,3.6,3.6,2.8,1.4,'metrics',['PK metric_id','FK model_key'])
box(a,7,3.6,2.8,1.4,'predictions',['PK prediction_id','FK id, model_key'])
box(a,3.6,1.0,2.8,1.4,'app_analyses',['PK analysis_id','FK client_id (nullable)','FK model_key'])
for x in [1.65,5,8.4]:link(a,(5,7.65),(x,6.7))
link(a,(1.65,3.6),(5,4.95));link(a,(5,3.6),(5,2.4));link(a,(1.65,3.6),(8.4,4.95));link(a,(1.65,3.6),(5,2.4));link(a,(5,7.65),(8.4,4.95))
a.text(.2,.25,'Les jointures BI vers outcomes ne sont pas toutes des FK SQL. Tables ML synthétiques séparées.',fontsize=7,color=INK)
fig.tight_layout(rect=[0,.025,1,.96]);fig.savefig(out/'schema-donnees.png',dpi=220,bbox_inches='tight',facecolor=PALE);plt.close(fig)
# UCI EDA from prepared CSVs
p=root/'data/processed/uci_taiwan'; clients=pd.read_csv(p/'uci_taiwan_clients.csv'); target=pd.read_csv(p/'uci_taiwan_target.csv'); hist=pd.read_csv(p/'uci_taiwan_monthly_history.csv'); feats=pd.read_csv(p/'uci_taiwan_features.csv')
df=clients.merge(target,on='ID').merge(feats.drop(columns=['ID']),left_on='ID',right_index=True,how='left')
fig,axs=plt.subplots(2,2,figsize=(16,11),facecolor=WHITE);fig.suptitle('UCI Taiwan — analyse exploratoire (30 000 clients)',fontsize=18,color=G,fontweight='bold')
counts=target.TARGET.value_counts().sort_index();axs[0,0].bar(['Sans défaut (0)','Défaut (1)'],[counts.get(0,0),counts.get(1,0)],color=[G,GOLD]);axs[0,0].set_title('Distribution de la cible');axs[0,0].set_ylabel('Nombre de clients');
axs[0,1].hist(clients.LIMIT_BAL,bins=35,color=G,edgecolor=WHITE);axs[0,1].set_title('Distribution des limites de crédit');axs[0,1].set_xlabel('Limite de crédit (TWD)');axs[0,1].set_ylabel('Nombre de clients')
monthly=hist.groupby('month_index').payment_status.agg(['mean','median']);axs[1,0].bar(monthly.index,monthly['mean'],color=G);axs[1,0].plot(monthly.index,monthly['median'],color=GOLD,marker='o',lw=2,label='Médiane');axs[1,0].axhline(0,color='#777',lw=.8);axs[1,0].set_title('Retards de remboursement par mois historique');axs[1,0].set_xlabel('Index du mois (4 à 9)');axs[1,0].set_ylabel('Statut moyen (codes UCI)');axs[1,0].legend()
cols=['LIMIT_BAL','AGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6','BILL_AMT1','PAY_AMT1','positive_delay_month_count','max_positive_delay_months','TARGET']; cols=[c for c in cols if c in df.columns];corr=df[cols].corr(numeric_only=True);sns.heatmap(corr,cmap=sns.diverging_palette(145,15,as_cmap=True),center=0,ax=axs[1,1],cbar_kws={'shrink':.75},square=False);axs[1,1].set_title('Corrélations — crédit, retards et cible');axs[1,1].tick_params(labelsize=7)
for ax in axs.flat[:3]:ax.grid(axis='y',alpha=.2)
fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(out/'uci-eda.png',dpi=220,bbox_inches='tight');plt.close(fig)
# merge same protocol images side by side, preserve plot pixels
paths=[root/'reports/week8/uci_taiwan/advanced/figures/advanced_oof_roc.png',root/'reports/week8/uci_taiwan/advanced/figures/advanced_oof_precision_recall.png']
ims=[Image.open(x).convert('RGB') for x in paths]
# normalize heights only, retain aspect and pixel data via Lanczos resize
h=max(im.height for im in ims); resized=[]
for im in ims:
 w=round(im.width*h/im.height);resized.append(im.resize((w,h),Image.Resampling.LANCZOS))
pad=28; canvas=Image.new('RGB',(sum(i.width for i in resized)+pad*3,h+pad*2),'white');x=pad
for im in resized:canvas.paste(im,(x,pad));x+=im.width+pad
canvas.save(out/'uci-roc-pr.png',quality=95)
print('generated',[(x.name,x.stat().st_size) for x in out.glob('*.png')])
