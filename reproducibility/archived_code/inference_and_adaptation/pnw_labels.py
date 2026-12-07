"""Candidate PNW label/evaluation contract; synthetic tests before real inference."""
import numpy as np
STARTS=(0,4500,9001); N=6000; L=15001
def _pick(x):
 if x is None:return None
 if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,float,np.integer,np.floating)) or not np.isfinite(x) or int(x)!=x or not 0<=x<L:raise ValueError('invalid phase annotation')
 return int(x)
def window_labels(kind,p=None,s=None):
 if kind not in ('event','noise'):raise ValueError('unknown class')
 p,s=_pick(p),_pick(s)
 if kind=='noise' and (p is not None or s is not None):raise ValueError('noise contains phase label')
 if p is not None and s is not None and p>=s:raise ValueError('P must precede S')
 y=np.zeros((3,3,N),dtype=np.float32);mask=np.zeros_like(y)
 if kind=='noise':mask[:]=1;return y,mask
 grid=np.arange(L,dtype=np.float32);full=[]
 for x in (p,s):full.append(None if x is None else np.exp(-.5*((grid-x)/10.)**2).astype(np.float32))
 det=np.zeros(L,dtype=np.float32)
 if p is not None and s is not None:det[max(0,p-100):min(L,s+500)]=1
 for i,start in enumerate(STARTS):
  for phase,arrival in enumerate((p,s),1):
   if arrival is not None and start<=arrival<start+N:
    y[i,phase]=full[phase-1][start:start+N];mask[i,phase]=1
  if p is not None and s is not None and any(x is not None and start<=x<start+N for x in (p,s)):
   y[i,0]=det[start:start+N];mask[i,0]=1
 return y,mask
def merge_phase(windows):
 x=np.asarray(windows,dtype=float)
 if x.shape!=(3,N) or not np.isfinite(x).all() or ((x<0)|(x>1)).any():raise ValueError('invalid probabilities')
 out=np.full(L,-np.inf)
 for s,row in zip(STARTS,x):out[s:s+N]=np.maximum(out[s:s+N],row)
 ix=int(out.argmax());return ix,float(out[ix])
def score_record(kind,p,s,d_scores,p_scores,s_scores,thresholds,tolerance=50):
 if kind not in ('event','noise'):raise ValueError('unknown class')
 p,s=_pick(p),_pick(s)
 if kind=='noise' and (p is not None or s is not None):raise ValueError('invalid noise labels')
 if p is not None and s is not None and p>=s:raise ValueError('invalid phase ordering')
 ds=np.asarray(d_scores,dtype=float)
 if ds.shape!=(3,) or not np.isfinite(ds).all() or ((ds<0)|(ds>1)).any():raise ValueError('invalid detection scores')
 if set(thresholds)!={'d','p','s'} or any(not 0<=float(v)<=1 for v in thresholds.values()):raise ValueError('invalid thresholds')
 if not isinstance(tolerance,int) or tolerance<0:raise ValueError('invalid tolerance')
 output={'d_record_trigger':bool(ds.max()>=thresholds['d']),'d_window_triggers':(ds>=thresholds['d']).tolist(),'phases':{}}
 for name,gt,scores in [('p',p,p_scores),('s',s,s_scores)]:
  ix,peak=merge_phase(scores);trigger=peak>=thresholds[name];known=kind=='noise' or gt is not None
  if not known:status='masked'
  elif kind=='noise':status='fp' if trigger else 'tn'
  elif not trigger:status='fn'
  elif abs(ix-gt)<=tolerance:status='tp'
  else:status='fp_and_fn'
  output['phases'][name]={'index':ix,'confidence':peak,'status':status}
 return output

def masked_multitask_bce(logits,labels,mask):
 import torch
 import torch.nn.functional as F
 if logits.shape!=labels.shape or logits.shape!=mask.shape or logits.ndim!=3 or logits.shape[1:]!=(3,N):raise ValueError('expected batch x 3 x 6000')
 if not torch.isfinite(logits).all() or not torch.isfinite(labels).all() or not torch.isfinite(mask).all():raise ValueError('nonfinite input')
 if ((labels<0)|(labels>1)).any() or not ((mask==0)|(mask==1)).all():raise ValueError('invalid labels or mask')
 raw=F.binary_cross_entropy_with_logits(logits,labels,reduction='none');terms=[]
 for i in range(3):
  count=mask[:,i].sum()
  if count>0:terms.append((raw[:,i]*mask[:,i]).sum()/count)
 if not terms:return logits.sum()*0
 return torch.stack(terms).mean()

def aggregate_records(records):
 counts={k:0 for k in ('event_total','event_detected','noise_total','noise_record_fp','noise_windows','noise_window_fp')}
 phases={k:{x:0 for x in ('tp','fp','fn','tn','masked')} for k in ('p','s')}
 for kind,r in records:
  if kind=='event':counts['event_total']+=1;counts['event_detected']+=int(r['d_record_trigger'])
  elif kind=='noise':counts['noise_total']+=1;counts['noise_record_fp']+=int(r['d_record_trigger']);counts['noise_windows']+=3;counts['noise_window_fp']+=sum(r['d_window_triggers'])
  else:raise ValueError('unknown class')
  for phase in ('p','s'):
   status=r['phases'][phase]['status']
   if status=='fp_and_fn':phases[phase]['fp']+=1;phases[phase]['fn']+=1
   elif status in phases[phase]:phases[phase][status]+=1
   else:raise ValueError('unknown phase status')
 def ratio(n,d):return n/d if d else None
 for z in phases.values():
  z['precision']=ratio(z['tp'],z['tp']+z['fp']);z['recall']=ratio(z['tp'],z['tp']+z['fn']);z['f1']=ratio(2*z['tp'],2*z['tp']+z['fp']+z['fn'])
 return {'counts':counts,'detection_recall':ratio(counts['event_detected'],counts['event_total']),'noise_record_fpr':ratio(counts['noise_record_fp'],counts['noise_total']),'noise_window_fpr':ratio(counts['noise_window_fp'],counts['noise_windows']),'phases':phases}
