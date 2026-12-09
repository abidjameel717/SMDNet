import zipfile,io,pandas as pd,numpy as np, pathlib,re
import argparse
from sklearn.metrics import confusion_matrix,roc_auc_score,matthews_corrcoef,f1_score
root=pathlib.Path(__file__).resolve().parents[1]
def read(s):
    matches=list(root.rglob(s+'.csv'))
    if len(matches)!=1: raise ValueError(f'Expected one file for {s}: {matches}')
    return pd.read_csv(matches[0],float_precision="round_trip")

t=read('R4_Paired_Predictions_With_Metadata'); v=read('R13C_Validation_Normalized_Predictions'); report=[]
def check(name,actual,expected):
 a=np.asarray(actual,float); b=np.asarray(expected,float); err=np.max(np.abs(a-b)); report.append(f'{name}: {"PASS" if err<1e-6 else "MISMATCH"}; {a.size} values; max abs difference {err:.9g}')
def metrics(y,p,th):
 tn,fp,fn,tp=confusion_matrix(y,p>=th,labels=[0,1]).ravel(); se=tp/(tp+fn); sp=tn/(tn+fp); return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(y),balanced_accuracy=(se+sp)/2,sensitivity=se,specificity=sp,macro_f1=f1_score(y,p>=th,average='macro'),mcc=matthews_corrcoef(y,p>=th),roc_auc=roc_auc_score(y,p),brier_score=np.mean((p-y)**2))
for file,df in [('R14B_Test_Threshold_Comparison',t),('R14A_Validation_Threshold_Search',v),('R4E_Threshold_Sensitivity',t)]:
 a=[];b=[]
 for r in read(file).to_dict('records'):
  enc=r.get('encoding','normalized'); p=df[r['model']+'_'+enc].values; y=df.label.values
  # vectorized counts for speed
  pred=p>=r['threshold']; tn=np.sum((y==0)&~pred); tp=np.sum((y==1)&pred); se=tp/sum(y==1); sp=tn/sum(y==0)
  m=dict(tn=tn,tp=tp,fp=sum(y==0)-tn,fn=sum(y==1)-tp,accuracy=(tn+tp)/len(y),balanced_accuracy=(se+sp)/2,sensitivity=se,specificity=sp)
  if file.startswith('R14B'): m=metrics(y,p,r['threshold'])
  for k,val in m.items():
   if k in r:a.append(val);b.append(r[k])
 check(file,a,b)
a=[];b=[]
for r in read('R4D_Reliability_Bins').to_dict('records'):
 p=t[r['model']+'_'+r['encoding']]; mask=(p>=r['lower'])&((p<r['upper']) if r['upper']<1 else (p<=1)); a.extend([mask.sum(),p[mask].mean(),t.label[mask].mean()]);b.extend([r['n'],r['mean_probability'],r['observed_fake_fraction']])
check('R4D reliability bins',a,b)

print("\n".join(report))
raise SystemExit(1 if any("MISMATCH" in r for r in report) else 0)
