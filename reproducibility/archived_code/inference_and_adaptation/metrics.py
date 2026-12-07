import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
GRID=[round(i*.05,2) for i in range(1,20)]
def counts(y,pos,score,truth,t,dt=50,w=None):
 w=np.ones(len(y)) if w is None else w;hit=score>=t;ok=(y==1)&hit&(abs(pos-truth)<=dt);fp=hit&~ok;fn=(y==1)&~ok;tp=float(w[ok].sum());f=float(w[fp].sum());n=float(w[fn].sum());return tp,f,n
def f1(c):
 tp,fp,fn=c;return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
def thresholds(d,lab,fixed_dp=None):
 y=lab[:,0];out={}
 for task in ['d','p','s']:
  if fixed_dp is not None and task in ['d','p']:out[task]=fixed_dp[task];continue
  best=None
  for t in GRID:
   if task=='d':
    hit=d['d']>=t;tp=float(((y==1)&hit).sum());fp=float(((y==0)&hit).sum());fn=float(((y==1)&~hit).sum())
   else:tp,fp,fn=counts(y,d[task+'i'],d[task],lab[:,1 if task=='p' else 2],t)
   score=(f1((tp,fp,fn)),tp/(tp+fn) if tp+fn else 0,-t)
   if best is None or score>best[0]:best=(score,t)
  out[task]=best[1]
 return out
def selection_objective(d,lab,t):
 p=counts(lab[:,0],d['pi'],d['p'],lab[:,1],t['p']);s=counts(lab[:,0],d['si'],d['s'],lab[:,2],t['s']);return ((f1(p)+f1(s))/2,s[0]/(s[0]+s[2]) if s[0]+s[2] else 0)
def scores(d,lab,t,w=None):
 y=lab[:,0];w=np.ones(len(y)) if w is None else w;pos=y==1;neg=~pos;det=d['d']>=t['d'];out={}
 for tol in [20,50]:
  for name,i in [('p',1),('s',2)]:
   c=counts(y,d[name+'i'],d[name],lab[:,i],t[name],tol,w);hit=pos&(d[name]>=t[name])&(abs(d[name+'i']-lab[:,i])<=tol);out[f'{name}_F1_{tol}']=f1(c);out[f'{name}_reference_effective_{tol}']=float(w[hit].sum()/w[pos].sum()) if w[pos].sum() else np.nan;out[f'D_gated_{name}_{tol}']=float(w[hit&det].sum()/w[pos].sum()) if w[pos].sum() else np.nan;out[f'{name}_peak_hit_{tol}']=float(w[pos&(abs(d[name+'i']-lab[:,i])<=tol)].sum()/w[pos].sum()) if w[pos].sum() else np.nan
 out['D_recall']=float(w[pos&det].sum()/w[pos].sum()) if w[pos].sum() else np.nan;out['reference_noise_record_FPR']=float(w[neg&det].sum()/w[neg].sum()) if w[neg].sum() else np.nan
 for name,i in [('p',1),('s',2)]:
  err=abs(d[name+'i'][pos]-lab[pos,i])/100;out[name+'_error_median_s']=float(np.median(err));out[name+'_error_p95_s']=float(np.quantile(err,.95))
 if w is None or np.all(w==1):
  ff,tt,_=roc_curve(y,d['z']);out['D_AUROC']=float(roc_auc_score(y,d['z']))
  for cap in [.01,.05]:
   j=np.searchsorted(ff,cap,side='right');xx=ff[:j];yy=tt[:j]
   if len(xx) and xx[-1]<cap:xx=np.r_[xx,cap];yy=np.r_[yy,np.interp(cap,ff[j-1:j+1],tt[j-1:j+1])]
   out['D_pAUC'+str(cap)]=float(np.trapezoid(yy,xx)/cap)
 return out
