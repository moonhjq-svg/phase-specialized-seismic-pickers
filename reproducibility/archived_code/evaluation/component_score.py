"""Custodial historical scoring. Export only aggregates and file hashes."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from evaluate import read, sha, write
from archived_custodian import load_reference

H=Path(__file__).resolve().parents[1]
META=H/"contract"
OUT=H/"aggregate"
BASE = Path(os.environ["CAGEO_BASELINE_ROOT"])
SEEDS=(41,42,43)
ARMS=("B3","KB_T","Dual-Joint-T","Ours","Joint-combo","Specialist-combo")
COMPARISONS=(("Dual-Joint-T","Ours"),("KB_T","Ours"),("B3","Ours"),
    ("KB_T","Dual-Joint-T"),("B3","Dual-Joint-T"),("B3","Joint-combo"),
    ("B3","Specialist-combo"),("Joint-combo","Specialist-combo"),
    ("Joint-combo","Dual-Joint-T"),("Specialist-combo","Ours"))
METRICS=tuple(f"{p}_{m}_{tol}" for p in "ps" for m in ("raw","effective","F1") for tol in (20,50))+(
    "D_recall","D_noise","Q","matched_band","matched_1pct","matched_2pct")
FIELDS=("d","p","s","pi","si")
SCORE={"__name__":"archive_metrics"}

def write_table(file,rows):
    with file.open("x",encoding="utf-8",newline="") as handle:
        out=csv.DictWriter(handle,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def build_draws(groups):
    _,g=np.unique(groups,return_inverse=True)
    n=int(g.max())+1
    rng=np.random.default_rng(20261127)
    w=np.ones((2001,n),np.int16)
    for start in range(0,2000,32):
        count=min(32,2000-start)
        sampled=rng.integers(0,n,size=(count,n))
        w[start+1:start+1+count]=np.array([np.bincount(x,minlength=n) for x in sampled])
    return g,w

def paired_ratio(bank,g,weights):
    keys=list(bank)
    matrix=np.stack([np.bincount(g,weights=v,minlength=weights.shape[1])
                     for k in keys for v in bank[k][:2]],axis=1)
    total=np.empty((len(weights),matrix.shape[1]))
    for start in range(0,len(weights),48):
        chunk=weights[start:start+48]
        total[start:start+len(chunk)]=chunk.astype(np.float64)@matrix
    return {k:bank[k][2]*SCORE["add_div"](total[:,2*j],total[:,2*j+1]) for j,k in enumerate(keys)}

def repair(old,new,lab,phase):
    col="ps".index(phase)+1
    valid=(lab[:,0]==1)&(lab[:,col]>=0)
    a=valid&(abs(old[phase+"i"]-lab[:,col])<=20)
    b=valid&(abs(new[phase+"i"]-lab[:,col])<=20)
    return valid,b&~a,a&~b,a&b,valid&~a&~b

def load_arms(domain,rows,bindings,ids):
    frozen={(r["seed"],r["arm"]):r for r in rows if r["domain"]==domain}
    target="s" if domain=="PNW" else "p"
    ours="B_half" if domain=="PNW" else "M_P_T"
    pred={}
    for (seed,arm),row in frozen.items():
        binding=bindings[f"{domain}:{seed}:{arm}"]
        assert sha(binding["path"])==binding["prediction_sha256"]
        assert binding["weight_sha256"]==row["weight_sha256"]
        with np.load(binding["path"],allow_pickle=False) as f:
            assert np.array_equal(ids,f["id"]), (domain,seed,arm)
            vals={k:f[k] for k in FIELDS}
        assert all(np.isfinite(v).all() for v in vals.values())
        pred[seed,arm]=(vals,row["thresholds"])
    arms={}
    for seed in SEEDS:
        for arm in ("B3","KB_T","Dual-Joint-T",ours):
            arms[seed,"Ours" if arm==ours else arm]=pred[seed,arm]
        b3,b=pred[seed,"B3"]
        for native,combo in (("Joint-native","Joint-combo"),("Specialist-native","Specialist-combo")):
            p,t=pred[seed,native]
            arms[seed,combo]=({**b3,target:p[target],target+"i":p[target+"i"]},{**b,target:t[target]})
        if domain=="PNW" and seed==42:
            p,t=arms[seed,"Dual-Joint-T"]
            assert t==b and all(np.array_equal(p[k],b3[k]) for k in FIELDS)
    return arms,target

def evaluate(domain,rows,bindings):
    ids,lab,comp=load_reference(domain)
    groups,weights=build_draws(comp)
    assert weights.shape==(2001,{"PNW":13474,"CRLBD":32175}[domain])
    arms,target=load_arms(domain,rows,bindings,ids)
    curves,cap,bank,stats,counts={},{},{},{},{}
    for (seed,arm),(p,t) in arms.items():
        for k,v in SCORE["mask_ratios"](p,lab,t).items():
            if k in METRICS: bank[seed,arm,k]=v
        if (domain,seed,arm)==("PNW",42,"Dual-Joint-T"):
            curves[seed,arm],cap[seed,arm]=curves[seed,"B3"],cap[seed,"B3"]
        else:
            curves[seed,arm],cap[seed,arm]=SCORE["curve"](p,t,lab,groups,weights,target)
        print(domain,seed,arm,"scored",flush=True)
    ceiling=min(cap.values())
    grid=SCORE["GRID"]
    support=grid<=ceiling+1e-12
    x=grid[support]
    assert len(x)>1
    for (seed,arm),curve in curves.items():
        stats[seed,arm,"matched_band"]=np.trapezoid(curve[:,support],x=x,axis=1)/(x[-1]-x[0])
        for pct,index in ((1,5),(2,15)):
            assert np.isclose(grid[index],pct)
            stats[seed,arm,f"matched_{pct}pct"]=curve[:,index] if support[index] else np.full(len(weights),np.nan)
    for seed in SEEDS:
        for a,b in COMPARISONS:
            ref,r,d,y,n=repair(arms[seed,a][0],arms[seed,b][0],lab,target)
            counts[seed,a,b]={k:int(v.sum()) for k,v in zip(("n","repairs","damage","both_correct","both_wrong"),(ref,r,d,y,n))}
            for k,v in (("repair_pct",r),("damage_pct",d),("net_pp",r.astype(int)-d)):
                bank[seed,a,b,k]=(v,ref,100)
    stats.update(paired_ratio(bank,groups,weights))
    absolute,diffs,repairs,grid_rows=[],[],[],[]
    tag=dict(domain=domain,role={"PNW":"Historical","CRLBD":"Temporal"}[domain],target_phase=target.upper(),
             noise_lo_pct=float(x[0]),noise_hi_pct=float(x[-1]),common_capacity_pct=ceiling)
    summ=SCORE["summary"]
    for seed in (*SEEDS,"mean"):
        seeds=SEEDS if seed=="mean" else (seed,)
        for arm in ARMS:
            for k in METRICS:
                expr=np.mean([stats[s,arm,k] for s in seeds],axis=0)
                absolute.append(dict(**tag,seed=seed,arm=arm,metric=k,
                       capacity_pct=cap[seed,arm] if seed!="mean" else "",**summ(expr)))
            for i in np.flatnonzero(support):
                expr=np.mean([curves[s,arm][:,i] for s in seeds],axis=0)
                grid_rows.append(dict(**tag,seed=seed,arm=arm,x_pct=round(float(grid[i]),2),**summ(expr)))
        for a,b in COMPARISONS:
            totals={k:sum(counts[s,a,b][k] for s in seeds) for k in counts[seeds[0],a,b]}
            pair=dict(**tag,seed=seed,reference=a,comparison=b)
            raw=f"{target}_raw_20"
            for k in METRICS:
                expr=np.mean([stats[s,b,k]-stats[s,a,k] for s in seeds],axis=0)
                if k==raw:
                    np.testing.assert_allclose(expr,np.mean([stats[s,a,b,"net_pp"] for s in seeds],axis=0),atol=1e-10,rtol=0)
                diffs.append(dict(**pair,metric=k,**summ(expr)))
            for k in ("repair_pct","damage_pct","net_pp"):
                repairs.append(dict(**pair,**totals,metric=k,**summ(np.mean([stats[s,a,b,k] for s in seeds],axis=0))))
    cohort=dict(records=len(ids),events=int((lab[:,0]==1).sum()),noise=int((lab[:,0]==0).sum()),
                components=int(groups.max())+1,role=tag["role"],noise_lo_pct=float(x[0]),noise_hi_pct=float(x[-1]),
                common_capacity_pct=ceiling)
    return cohort,(absolute,diffs,repairs,grid_rows)

def main():
    release=read(META/"release.json")
    lock=read(META/"prediction_lock.json")
    assert sha(META/"frozen_models.json")==release["lock_sha256"]==lock["lock_sha256"]
    assert sha(META/"PROTOCOL.md")==release["protocol_sha256"]
    assert sha(__file__)==lock["scoring_sha256"]
    path=BASE/"score.py"
    assert sha(path)==release["code_sha256"]["archive_score.py"]
    exec(compile(path.read_text(),str(path),"exec"),SCORE)
    totals=[[],[],[],[]]
    cohorts={}
    for d in ("PNW","CRLBD"):
        cohorts[d],scores=evaluate(d,read(META/"frozen_models.json")["models"],lock["predictions"])
        for a,b in zip(totals,scores): a.extend(b)
    names=("metrics.csv","contrasts.csv","repair_damage.csv","matched_noise_curves.csv")
    for name,rows in zip(names,totals): write_table(OUT/name,rows)
    write(OUT/"scoring_receipt.json",dict(cohorts=cohorts,prediction_lock_sha256=sha(META/"prediction_lock.json"),
        forward_windows=lock["forward_windows"],training_updates=0,reused_predictions=18,
        outputs={n:sha(OUT/n) for n in names}))

if __name__=="__main__": main()
