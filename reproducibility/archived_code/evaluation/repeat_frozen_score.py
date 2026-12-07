"""Score paired repeat fits with archived component bootstrap and common noise support."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import archived_score as archive
from archived_custodian import load_reference
from evaluate import read, sha, write

ROOT=Path(__file__).resolve().parents[1]
META=ROOT/"contract"
OUT=ROOT/"aggregate"
SCORER=archive.SCORE
METRICS=archive.METRICS[:-3]
MATCHED=archive.METRICS[-3:]

def describe(points):
    x=np.asarray(points).reshape(3,2)
    names=("median_pp","min_pp","max_pp","run_sd_pp","positive_runs","zero_runs","negative_runs",
           "positive_fraction","within_subset_pooled_sd_pp","subset_mean_sd_pp",
           "between_subset_sd_at_stream1_pp","between_subset_sd_at_stream2_pp")
    if not np.all(np.isfinite(x)):
        return dict.fromkeys(names)
    values=(float(np.median(x)),float(x.min()),float(x.max()),float(x.std(ddof=1)),
            int((x>0).sum()),int((x==0).sum()),int((x<0).sum()),float((x>0).mean()),
            float(np.sqrt(x.var(axis=1,ddof=1).mean())),float(x.mean(axis=1).std(ddof=1)),
            float(x[:,0].std(ddof=1)),float(x[:,1].std(ddof=1)))
    return dict(zip(names,values))

def score_cell(rows, predictions, reference, bootstrap):
    domain,model=rows[0]["domain"],rows[0]["model"]
    target="s" if domain=="PNW" else "p"
    raw=target+"_raw_20"
    tag=dict(domain=domain,cohort="Historical" if domain=="PNW" else "Temporal",model=model,target=target.upper())
    ids,lab,comp=reference
    groups,weights=bootstrap
    inputs,curves,caps,bank,traces={},{},{},{},{}
    for row in rows:
        arm=row["arm"]
        pred=predictions[arm]
        p=Path(pred["path"])
        assert sha(p)==pred["prediction_sha256"] and pred["weight_sha256"]==row["weight_sha256"]
        with np.load(p,allow_pickle=False) as f:
            assert np.array_equal(f["id"].astype("U64"),ids.astype("U64"))
            peaks={k:f[k] for k in archive.FIELDS}
        assert all(v.shape==(len(ids),) and np.isfinite(v).all() for v in peaks.values())
        inputs[row["label_subset"],int(row["teacher_pair"]),row["name"][1]]=(arm,peaks,row["training_rng"])
        thresholds=row["thresholds"]
        ratios=SCORER["mask_ratios"](peaks,lab,thresholds)
        for metric in METRICS:
            bank[arm,metric]=ratios[metric]
        curves[arm],caps[arm]=SCORER["curve"](peaks,thresholds,lab,groups,weights,target)
        print(domain,model,arm,"scored",flush=True)
    pairs=[]
    for subset in sorted({r["label_subset"] for r in rows}):
        for stream in (1,2):
            joint,kj,train_rng=inputs[subset,stream,"J"]
            specialist,ks,other_rng=inputs[subset,stream,"S"]
            assert train_rng==other_rng
            valid,repaired,damaged,hit,miss=archive.repair(kj,ks,lab,target)
            traces[subset,stream]=dict(zip(("reference_picks","repairs","damage","both_hit","both_miss"),
                                            map(lambda x:int(x.sum()),(valid,repaired,damaged,hit,miss))))
            bank[specialist,"net_raw"]=(repaired.astype(int)-damaged,valid,100)
            pairs.append((subset,stream,train_rng,joint,specialist))
    assert len(pairs)==6 and len(inputs)==12
    values=archive.paired_ratio(bank,groups,weights)
    grid=np.asarray(SCORER["GRID"])
    keep=grid<=min(caps.values())+1e-12
    support=grid[keep]
    band=dict(band_lo=round(float(support[0]),1) if len(support)>1 else None,
              band_hi=round(float(support[-1]),1) if len(support)>1 else None)
    unavailable=np.full(len(weights),np.nan)
    assert np.allclose(grid[[5,15]],[1,2])
    for arm,v in curves.items():
        values[arm,"matched_band"]=(np.trapezoid(v[:,keep],x=support,axis=1)/(support[-1]-support[0])
                                     if len(support)>1 else unavailable)
        values[arm,"matched_1pct"]=v[:,5] if keep[5] else unavailable
        values[arm,"matched_2pct"]=v[:,15] if keep[15] else unavailable
    summary=SCORER["summary"]
    pair_rows,summary_rows,roster_rows,absolute,grid_rows=[],[],[],[],[]
    for metric in (*METRICS,*MATCHED):
        differences=[]
        for subset,stream,rng,joint,specialist in pairs:
            a,b=values[joint,metric],values[specialist,metric]
            diff=b-a
            differences.append(diff)
            counts=traces[subset,stream] if metric==raw else dict.fromkeys(traces[subset,stream])
            if metric==raw:
                np.testing.assert_allclose(diff,values[specialist,"net_raw"],atol=1e-10,rtol=0)
            identity=dict(**tag,subset=subset,stream=stream,training_rng=rng)
            pair_rows.append(dict(**identity,metric=metric,**band,joint=summary(a)["value"],
                                  specialist=summary(b)["value"],**counts,**summary(diff)))
            for name,arm,v in (("joint",joint,a),("specialist",specialist,b)):
                absolute.append(dict(**identity,arm=name,run_id=arm,metric=metric,**band,**summary(v)))
        summary_rows.append(dict(**tag,metric=metric,pairs=6,**band,**describe([d[0] for d in differences]),
                                 **summary(np.mean(differences,axis=0))))
        for i in range(3):
            a,b=differences[2*i:2*i+2]
            roster_rows.append(dict(**tag,subset=pairs[2*i][0],metric=metric,
                                    stream1=summary(a)["value"],stream2=summary(b)["value"],
                                    stream2_minus_stream1=summary(b-a)["value"],**summary((a+b)/2)))
    for subset,stream,rng,joint,specialist in pairs:
        for name,arm in (("joint",joint),("specialist",specialist)):
            for j,rate in enumerate(grid):
                grid_rows.append(dict(**tag,subset=subset,stream=stream,training_rng=rng,arm=name,run_id=arm,
                                      noise_pct=round(float(rate),1),in_common=bool(keep[j]),**summary(curves[arm][:,j])))
    return pair_rows,summary_rows,roster_rows,absolute,grid_rows

def score_cohort(spec, models, predictions):
    domain,expected,component_expected=spec
    ref=load_reference(domain)
    assert len(ref[0])==expected
    group_weights=archive.build_draws(ref[-1])
    assert group_weights[1].shape==(2001,component_expected)
    outputs=[[],[],[],[],[]]
    for model in ("LDR","LEQ"):
        rows=[r for r in models if (r["domain"],r["model"])==(domain,model)]
        assert len(rows)==12
        for out,table in zip(outputs,score_cell(rows,predictions,ref,group_weights)):
            out.extend(table)
    return domain,dict(records=expected,components=component_expected,component_draws=2000),outputs

def main():
    release=read(META/"release.json")
    lock=read(META/"frozen_models.json")
    pred=read(META/"prediction_lock.json")
    assert sha(__file__)==pred["scoring_sha256"]
    assert sha(META/"role_audit.json")==release["role_audit_sha256"]
    assert sha(META/"frozen_models.json")==release["lock_sha256"]==pred["lock_sha256"]
    assert sha(META/"release.json")==pred["release_sha256"]
    assert all(sha(META/name)==digest for name,digest in release["reference_sha256"].items())
    source=archive.BASE/"score.py"
    assert sha(source)==pred["metric_code_sha256"]
    exec(compile(source.read_text(),str(source),"exec"),SCORER)
    assert len(lock["models"])==len(pred["predictions"])==48
    outputs=[[],[],[],[],[]]
    cohort_receipt={}
    specs=(("PNW",28665,13474),("CRLBD",63330,32175))
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context("fork")) as executor:
        jobs=[executor.submit(score_cohort,spec,lock["models"],pred["predictions"]) for spec in specs]
        for job in jobs:
            domain,cohort,tables=job.result()
            cohort_receipt[domain]=cohort
            for out,table in zip(outputs,tables):
                out.extend(table)
    files=("paired_runs.csv","summary.csv","label_subset_breakdown.csv","absolute_metrics.csv","matched_noise_curves.csv")
    for name,rows in zip(files,outputs):
        archive.write_table(OUT/name,rows)
    write(OUT/"scoring_receipt.json",dict(cohorts=cohort_receipt,models=48,pairs=24,
        forward_windows=pred["forward_windows"],training_updates=0,reselection=0,recalibration=0,other_sealed_cohorts_accessed=0,
        prediction_lock_sha256=sha(META/"prediction_lock.json"),outputs={n:sha(OUT/n) for n in files}))

if __name__=="__main__":
    main()
