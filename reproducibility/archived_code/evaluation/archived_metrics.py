"""Custodial scoring with bounded component-bootstrap batches."""
import csv
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(os.environ["CAGEO_BASELINE_ROOT"])
PNW = Path(os.environ["CAGEO_PNW_RUNTIME_ROOT"])
CR = Path(os.environ["CAGEO_CRLBD_RUNTIME_ROOT"])
SEEDS=(41,42,43)
GRID=np.linspace(.5,3,26)

def read(p):return json.loads(Path(p).read_bytes())

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for x in iter(lambda:f.read(8<<20),b""):h.update(x)
    return h.hexdigest()

def historical(domain):
    if domain=="CRLBD":
        ref=CR/"scoring_input/reference.npz"
        assert digest(ref)==read(ROOT/"cr_reference.json")["ref_sha256"]
        with np.load(ref,allow_pickle=False) as f:
            ids,lab,g=(f[k] for k in ("id","lab","component"))
        assert len(ids)==63330
    else:
        ref=PNW/"frozen_joint_adaptation_confirmation_20261119_v1/sealed_worker/membership.npz"
        assert digest(ref)==read(ROOT/"holdout_release.json")["membership_sha256"]
        with np.load(ref,allow_pickle=False) as f:
            ids,g,rows=(f[k] for k in ("ids","component","rows"))
        with h5py.File(PNW/"data/target_final_test/role.hdf5","r") as f:
            assert np.array_equal(f["opaque_id"].asstr()[rows],ids)
            lab=f["labels"][rows]
        assert len(ids)==28665
    _,component=np.unique(g,return_inverse=True)
    return ids.astype("U64"),lab,component,None

def checked(path,ids,sha):
    assert digest(path)==sha
    with np.load(path,allow_pickle=False) as f:
        assert np.array_equal(f["id"].astype("U64"),ids)
        return {k:f[k] for k in f.files if k!="id"}

def load(domain,role):
    refs=ROOT/"private"/f"{domain}.npz"
    dev=None
    if role=="Dev":
        assert digest(refs)==read(ROOT/"dev_archive_lock.json")[domain]["sha256"]
        with np.load(refs,allow_pickle=False) as f:dev=dict(f)
        ids,lab,component,draw=(dev[k] for k in ("id","lab","component","draws"))
    else:
        ids,lab,component,draw=historical(domain)
    assert len(ids)==len(set(ids))
    rows=read(ROOT/"frozen_ldr.json")["models"]
    earlier=read(ROOT/"ldr_historical_predictions.json")["predictions"]
    lock=read(ROOT/"thresholds.json")
    weights=read(ROOT/"contract.json")["models"]
    picks={}
    lineage={}
    for seed in SEEDS:
        for arm in ("B3","KB_T","B_half" if domain=="PNW" else "M_P_T"):
            r=next(r for r in rows if (r["domain"],r["seed"],r["arm"])==(domain,seed,arm))
            if dev is None:
                entry=earlier[f"{domain}:{seed}:{arm}"]
                assert entry["weight_sha256"]==r["weight_sha256"]
                pred=checked(entry["path"],ids,entry["prediction_sha256"])
                lineage[f"{seed}:{arm}"]=entry
            else:
                pred={k:dev[f"{seed}_{arm}_{k}"] for k in ("d","p","s","pi","si")}
                lineage[f"{seed}:{arm}"]=dict(path=str(refs),weight_sha256=r["weight_sha256"])
            picks[seed,arm]=(pred,r["thresholds"])
        for arm in ("eqtransformer","phasenet","B1"):
            name=f"B1_{seed}" if arm=="B1" else arm
            stem=f"{domain}_{role}_{name}"
            path=ROOT/"private"/stem/(stem+".npz")
            receipt=read(path.with_suffix(".json"))
            assert receipt["weight"]==weights[name]["sha256"]
            pred=checked(path,ids,receipt["sha256"])
            picks[seed,arm]=(pred,lock[f"{domain}:{name}"])
            lineage[f"{seed}:{arm}"]=dict(path=str(path),weight_sha256=receipt["weight"],prediction_sha256=receipt["sha256"])
    output=ROOT/"private"/f"{domain}_{role}_identity.npz"
    np.savez_compressed(output,id=ids,order=np.arange(len(ids)))
    output.chmod(0o600)
    receipt={"count":len(ids),"events":int((lab[:,0]==1).sum()),"component_count":int(component.max()+1),
             "identity_sha256":digest(output),"lineage":lineage}
    return lab,component,draw,picks,receipt

def mask_ratios(pred,lab,th):
    e=lab[:,0]==1
    z=~e
    out={}
    joint="d" in pred
    d=pred["d"]>=th["d"] if joint else None
    if joint:
        q=d&((pred["p"]>=th["p"])|(pred["s"]>=th["s"]))
        out.update(D_recall=(e&d,e,100),D_noise=(z&d,z,100),Q=(z&q,z,100))
    for col,p in enumerate("ps",1):
        ref=e&np.isfinite(lab[:,col])&(lab[:,col]>=0)
        report=pred[p]>=th[p]
        error=np.abs(pred[p+"i"].astype(np.float64)-lab[:,col])
        seen=ref&report
        out[p+"_noise"]=(z&report,z,100)
        out[p+"_coverage"]=(seen,ref,100)
        out[p+"_MAE_s"]=(np.where(seen,error*.01,0),seen,1)
        for tol in (20,50):
            right=ref&(error<=tol)
            tp=right&report
            fp=report&(z|ref)&~tp
            fn=ref&~tp
            out[f"{p}_raw_{tol}"]=(right,ref,100)
            out[f"{p}_F1_{tol}"]=(2*tp,2*tp+fp+fn,100)
            if joint:out[f"{p}_effective_{tol}"]=(d&tp,ref,100)
    return out

def summary(v):
    x=v[1:][np.isfinite(v[1:])]
    point=float(v[0]) if np.isfinite(v[0]) else None
    return dict(value=point,lo95=float(np.quantile(x,.025)) if len(x) else None,
                hi95=float(np.quantile(x,.975)) if len(x) else None,valid_draws=len(x))

def add_div(num,den):
    return np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0)

def curve(pred,t,lab,g,weights,phase):
    col=1 if phase=="p" else 2
    e=(lab[:,0]==1)&(lab[:,col]>=0)
    noise=lab[:,0]==0
    d=pred["d"]>=t["d"]
    right=e&(abs(pred[phase+"i"].astype(np.int64)-lab[:,col])<=20)
    i=np.flatnonzero(d)
    if len(i)==0:
        return np.full((len(weights),len(GRID)),np.nan),0
    i=i[np.argsort(-pred[phase][i],kind="stable")]
    v=pred[phase][i]
    starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
    result=[]
    capacity=None
    for w in np.array_split(weights,np.ceil(len(weights)/32).astype(int)):
        base=w[:,g]
        noise_n=base[:,noise].sum(axis=1,dtype=np.int64)
        event_n=base[:,e].sum(axis=1,dtype=np.int64)
        s=base[:,i]
        x=np.c_[np.zeros(len(s)),np.cumsum(np.add.reduceat(s*noise[i],starts,axis=1),axis=1)]/noise_n[:,None]*100
        y=np.c_[np.zeros(len(s)),np.cumsum(np.add.reduceat(s*right[i],starts,axis=1),axis=1)]/event_n[:,None]*100
        if capacity is None:capacity=float(x[0,-1])
        block=[]
        for xx,yy in zip(x,y):
            j=(np.searchsorted(xx,GRID+1e-12,side="right")-1).clip(0)
            k=(j+1).clip(0,len(xx)-1)
            span=xx[k]-xx[j]
            f=np.divide(GRID-xx[j],span,out=np.zeros_like(GRID),where=span>0).clip(0,1)
            block.append(np.where(GRID<=xx[-1]+1e-12,yy[j]+f*(yy[k]-yy[j]),np.nan))
        result.extend(block)
    result=np.asarray(result)
    finite=result[np.isfinite(result)]
    assert not len(finite) or (finite.min()>=0 and finite.max()<=100)
    return result,capacity

def evaluate(domain,role):
    lab,g,draw,picks,receipt=load(domain,role)
    groups=int(g.max()+1)
    if draw is None:
        rng=np.random.default_rng(20261127)
        draw=np.empty((2000,groups),np.int16)
        for start in range(0,2000,32):
            n=min(start+32,2000)-start
            sampled=rng.integers(0,groups,size=(n,groups))
            draw[start:start+n]=np.array([np.bincount(x,minlength=groups) for x in sampled])
    weights=np.vstack((np.ones(groups,np.int16),draw))
    series={}
    curves={}
    capacities={}
    values=[]
    for (seed,arm),(pred,t) in picks.items():
        for metric,(num,den,factor) in mask_ratios(pred,lab,t).items():
            values.append(((seed,arm,metric),factor,
                           np.bincount(g,weights=num,minlength=groups),
                           np.bincount(g,weights=den,minlength=groups)))
    bank=np.stack([column for _,_,num,den in values for column in (num,den)],axis=1)
    totals=np.empty((2001,bank.shape[1]))
    for start in range(0,2001,48):
        totals[start:start+48]=weights[start:start+48].astype(np.float64)@bank
    for j,(key,factor,_,_) in enumerate(values):
        series[key]=factor*add_div(totals[:,j*2],totals[:,j*2+1])
    phase="s" if domain=="PNW" else "p"
    for (seed,arm),(pred,t) in picks.items():
        if "d" in pred:
            curves[seed,arm],capacities[seed,arm]=curve(pred,t,lab,g,weights,phase)
    common=min(capacities.values())
    support=GRID<=common+1e-12
    if support.sum()>1:
        for (seed,arm),a in curves.items():
            series[seed,arm,"matched_effective"]=np.trapezoid(a[:,support],x=GRID[support],axis=1)/(GRID[support][-1]-GRID[support][0])
    metric_rows=[];delta_rows=[];curve_rows=[]
    ours="B_half" if domain=="PNW" else "M_P_T"
    contrasts=((ours,"phasenet"),(ours,"eqtransformer"),("B3","B1"),(ours,"KB_T"))
    def band_average(a,mask):
        x=GRID[mask]
        return np.trapezoid(a[:,mask],x=x,axis=1)/(x[-1]-x[0])
    for seed in (*SEEDS,"mean"):
        subset=SEEDS if seed=="mean" else (seed,)
        result={(a,m):np.mean([series[s,a,m] for s in subset],axis=0) for s,a,m in series if s==41}
        for (arm,metric),v in result.items():
            metric_rows.append(dict(domain=domain,role=role,seed=seed,arm=arm,metric=metric,**summary(v)))
        for a,b in contrasts:
            for arm,metric in result:
                if arm==a and (b,metric) in result:
                    delta_rows.append(dict(domain=domain,role=role,seed=seed,comparison=f"{a}−{b}",
                        metric=metric,noise_low_pct="",noise_high_pct="",**summary(result[a,metric]-result[b,metric])))
            if (41,a) in curves and (41,b) in curves:
                ceiling=min(capacities[s,arm] for s in subset for arm in (a,b))
                pair_support=GRID<=ceiling+1e-12
                if pair_support.sum()>1:
                    diffs=[band_average(curves[s,a],pair_support)-band_average(curves[s,b],pair_support) for s in subset]
                    delta_rows.append(dict(domain=domain,role=role,seed=seed,comparison=f"{a}−{b}",
                        metric="matched_effective_pair",noise_low_pct=round(GRID[pair_support][0],2),
                        noise_high_pct=round(GRID[pair_support][-1],2),**summary(np.mean(diffs,axis=0))))
        for s,arm in curves:
            if s!=41:continue
            points=np.mean([curves[k,arm] for k in subset],axis=0)
            for j,target in enumerate(GRID):
                curve_rows.append(dict(domain=domain,role=role,seed=seed,arm=arm,
                    target_noise_pct=round(target,2),common_support=bool(support[j]),**summary(points[:,j])))
    receipt.update(common_noise_pct_ceiling=common,comparison_grid=GRID[support].tolist(),paired_draws=2000)
    return metric_rows,delta_rows,curve_rows,receipt

def main():
    arrays=[[],[],[]]
    receipts={}
    for domain in ("PNW","CRLBD"):
        for role in ("Dev","Historical"):
            *rows,rec=evaluate(domain,role)
            for out,incoming in zip(arrays,rows):out.extend(incoming)
            receipts[domain+":"+role]=rec
            print(domain,role,"scored",flush=True)
    places=ROOT/"aggregate"
    for name,rows in zip(("metrics","contrasts","curves"),arrays):
        with (places/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    (places/"scoring_receipt.json").write_text(json.dumps(receipts,indent=2),encoding="utf-8")

if __name__=="__main__":main()
