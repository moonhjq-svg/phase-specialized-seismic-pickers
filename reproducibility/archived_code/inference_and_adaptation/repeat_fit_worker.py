"""Run the frozen factorial design in the original role-isolated runtime."""
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import s_worker as core
from peer_student import admission, bn_snapshot, merge, time_distribution, use_native_eval_lstm

W=Path('/work')
OUT=W/'results'
SIZE=6000


def load(cfg,path):
    if cfg['model']=='LDR':
        return core.native(path)
    from peer_LEQ import LEQNetCodeRecipePeerMT
    model=LEQNetCodeRecipePeerMT()
    state=torch.load(path,map_location='cpu',weights_only=path.parent!=W/'source')
    model.load_state_dict(state.get('model',state.get('model_state_dict',state)),strict=True)
    assert sum(p.numel() for p in model.parameters())==89671
    return model.cuda()


def support_checks(cfg):
    assert all(core.sha(W/name)==h for name,h in cfg['files'].items())
    assert cfg['domain']==os.environ['SF_DOMAIN']
    assert not any((W/name).exists() for name in ('test','reference','historical'))


def arrays(path,domain):
    with np.load(path,allow_pickle=False) as data:
        ids,x,lab=data['id'],data['x'],data['lab']
    assert len(ids)==len(set(ids))==200 and (lab[:,0]==1).sum()==100
    if domain=='CRLBD':
        x=core.windows(x)
    assert x.shape==(200,3,3,SIZE) and x.dtype==np.float32 and np.isfinite(x).all()
    return ids,x,lab


def training_data(cfg):
    ids,x,lab=arrays(W/'train/train.npz',cfg['domain'])
    selection_id,selection,ref=arrays(W/'train/selection.npz',cfg['domain'])
    assert not set(ids)&set(selection_id)
    y,m=core.targets(lab)
    return ids,*(torch.from_numpy(a).cuda() for a in (x,y,m)),selection,ref


def unlabelled(cfg):
    ids=np.load(W/'u/id.npy',allow_pickle=False)
    if cfg['domain']=='PNW':
        x=np.load(W/'u/x.npy',mmap_mode='r',allow_pickle=False)
    else:
        with np.load(W/'u/u.npz',allow_pickle=False) as f:
            assert f.files==['id','x'] and np.array_equal(ids,f['id'])
            x=core.windows(f['x'])
    assert len(ids)==len(set(ids))==3000 and x.shape==(3000,3,3,SIZE)
    return ids,x


def preflight(cfg):
    seed=2026120311
    core.configure(seed)
    assert core.synthetic_sf()['earliest']
    ids,x,y,m,_,_=training_data(cfg)
    uids,ux=unlabelled(cfg)
    assert not set(ids.astype('U64'))&set(uids.astype('U64'))
    model=load(cfg,W/'source/source.pt')
    initial=core.statehash(model)
    index=core.batches(seed)[0]
    prob=core.wrapped(model.train(),x[index].flatten(0,1))
    assert prob.shape==(96,3,SIZE) and torch.isfinite(prob).all()
    loss=core.losses(prob,y[index].flatten(0,1),m[index].flatten(0,1))[0]
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
    assert float(grad)>0
    model.zero_grad(set_to_none=True)
    probe=torch.from_numpy(ux[:1].copy()).flatten(0,1).cuda()
    model.eval()
    before=bn_snapshot(model)
    with torch.no_grad():
        reference=core.wrapped(model,probe).sigmoid()
    if cfg['model']=='LEQ':
        use_native_eval_lstm(model)
    pred=core.wrapped(model,probe)
    torch.testing.assert_close(reference,pred.sigmoid().detach(),rtol=1e-4,atol=2e-5)
    pred.square().mean().backward()
    assert all(torch.equal(a,b) for a,b in zip(before,bn_snapshot(model)))
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    core.jwrite(OUT/'preflight.json',dict(train_records=len(ids),unlabelled_records=len(uids),source_state=initial,
        first_supervised_batch=hashlib.sha256(ids[index].tobytes()).hexdigest(),finite_gradients=True,updates=0))


def teacher_loss(model,cfg,run,arrays,index):
    _,x,y,m,_,_=arrays
    logits=core.wrapped(model.train(),x[index].flatten(0,1))
    joint,_,terms,counts=core.losses(logits,y[index].flatten(0,1),m[index].flatten(0,1))
    if run['stage']=='joint_teacher':
        return joint
    return terms['dps'.index(cfg['phase'])]/(counts>0).sum().clamp_min(1)


def save_candidate(model,cfg,run,path,step,selection,ref):
    pred=core.extract(model,selection)
    phase=cfg['phase'] if run['stage'].endswith('teacher') else 'p'
    col='dps'.index(phase)
    events=ref[:,0]==1
    hits=int((abs(pred[phase+'i'][events]-ref[events,col])<=20).sum())
    th=core.thresholds(pred,ref)
    file=path/f'{step:03}.pt'
    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},step=step,run_id=run['run_id']),file)
    return dict(step=step,hits=hits,thresholds=th,weight_sha256=core.sha(file),state_sha256=core.statehash(model),
                joint_score=list(core.selection_objective(pred,ref,th)))


def joint_choice(candidates):
    best=candidates[1]
    for row in candidates[2:]:
        f1,recall=row['joint_score']
        old_f1,old_recall=best['joint_score']
        if f1>old_f1+1e-6 or (abs(f1-old_f1)<=1e-6 and recall>old_recall+1e-6):
            best=row
    return best


def train(cfg,run,arrays,source,expected_state,student=None):
    seed=run['training_rng']
    core.configure(seed)
    model=load(cfg,source)
    initial=core.statehash(model)
    if expected_state:
        assert initial==expected_state
    if student and cfg['model']=='LEQ':
        use_native_eval_lstm(model)
    optimizer,schedule=core.opt_for(model)
    path=OUT/run['name']
    path.mkdir()
    ids,*_,selection,ref=arrays
    order=core.batches(seed)
    if student:
        uids,ux,base,target,thresholds=student
        u_order=torch.randperm(len(uids),generator=torch.Generator().manual_seed(20261125+seed)).numpy().reshape(500,6)
    h,u=hashlib.sha256(),hashlib.sha256()
    candidates,eligibility=[],[]
    start=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (path/'updates.jsonl').open('x') as log:
        for step in range(501):
            if step:
                ix=order[step-1]
                h.update(ids[ix].tobytes())
                optimizer.zero_grad(set_to_none=True)
                if student:
                    ui=u_order[step-1]
                    u.update(uids[ui].tobytes())
                    loss,checks=student_loss(model,cfg,arrays,ix,ux,ui,base,target,thresholds)
                    eligibility.append(checks)
                else:
                    loss=teacher_loss(model,cfg,run,arrays,ix)
                assert torch.isfinite(loss)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                lr=optimizer.param_groups[0]['lr']
                optimizer.step()
                core.record_update(log,dict(step=step,records=len(ix),train_batch_sha256=h.hexdigest(),
                        u_batch_sha256=u.hexdigest() if student else None,lr=lr,loss=float(loss.detach()),grad=float(grad),
                        admitted=int(checks.all(axis=1).sum()) if student else None))
            if step%25:
                continue
            if step:
                schedule.step()
            candidates.append(save_candidate(model,cfg,run,path,step,selection,ref))
            if step%100==0:
                print(run['run_id'],step,flush=True)
    chosen=max(candidates,key=lambda r:(r['hits'],-r['step']))
    lock=dict(run=run,initial=initial,choice=chosen,candidates=candidates,updates=500,
              seconds=perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated())
    if run['name']=='J0':
        lock['b3']=joint_choice(candidates)
    if student:
        checks=np.concatenate(eligibility)
        lock['admission']=dict(admitted=int(checks.all(axis=1).sum()),passes=checks.sum(axis=0).tolist(),
            mask_sha256=hashlib.sha256(checks.all(axis=1).tobytes()).hexdigest(),thresholds=thresholds)
    core.jwrite(path/'lock.json',lock)
    return lock, dict(zip((int(i) for i in u_order.ravel()),checks.all(axis=1))) if student else None


def student_loss(model,cfg,arrays,ix,ux,ui,base,target,thresholds):
    _,x,y,m,_,_=arrays
    column='dps'.index(cfg['phase'])
    score=core.wrapped(model.train(),x[ix].flatten(0,1))
    supervised=core.losses(score,y[ix].flatten(0,1),m[ix].flatten(0,1))[0]
    scores=base[ui].copy()
    scores[:,:,column:column+1]=target[ui]
    t=torch.from_numpy(scores).cuda()
    before=bn_snapshot(model)
    pred=core.wrapped(model.eval(),torch.from_numpy(ux[ui]).flatten(0,1).cuda())
    assert all(torch.equal(a,b) for a,b in zip(before,bn_snapshot(model)))
    model.train()
    dense=F.binary_cross_entropy_with_logits(pred,t.flatten(0,1))
    merged=merge(t)
    checks=admission(merged,thresholds)
    gate=checks.all(dim=1)
    s=time_distribution(merge(pred.reshape(-1,3,3,SIZE)[:,:,1:].sigmoid()))
    target=time_distribution(merged[:,1:])
    distance=.5*((s+1e-12).sqrt()-(target+1e-12).sqrt()).square().sum(dim=-1)
    timing=.025*(distance.sum(dim=1)*gate).sum()/gate.sum().clamp_min(1)
    return supervised+dense+timing,checks.cpu().numpy()


@torch.inference_mode()
def cache(cfg,arm,choice,x,scratch,column=None):
    model=load(cfg,W/'weights'/f'{arm}.pt').eval()
    assert core.statehash(model)==choice['state_sha256']
    shape=(3000,3,3 if column is None else 1,SIZE)
    dest=np.lib.format.open_memmap(scratch/f'{arm}.npy',mode='w+',dtype=np.float32,shape=shape)
    for i in range(0,3000,8):
        pred=core.wrapped(model,torch.from_numpy(x[i:i+8].copy()).flatten(0,1).cuda()).sigmoid().reshape(-1,3,3,SIZE)
        assert torch.isfinite(pred).all()
        if column is not None:
            pred=pred[:,:,column:column+1]
        dest[i:i+len(pred)]=pred.cpu().numpy()
    dest.flush()
    assert core.statehash(model)==choice['state_sha256']
    return dest


def teachers(cfg):
    assert not (W/'u').exists() and not (W/'dev').exists()
    data=training_data(cfg)
    for run in cfg['runs']:
        train(cfg,run,data,W/'source/source.pt',cfg['initial'])


def students(cfg):
    assert not (W/'dev').exists()
    data=training_data(cfg)
    ids,x=unlabelled(cfg)
    choices=cfg['choices']
    col='dps'.index(cfg['phase'])
    with TemporaryDirectory(dir=OUT) as scratch:
        base=cache(cfg,'B3',choices['B3'],x,Path(scratch))
        masks={}
        for run in cfg['runs']:
            arm=run['target_name']
            target=cache(cfg,arm,choices[arm],x,Path(scratch),col)
            th={**choices['B3']['thresholds'],cfg['phase']:choices[arm]['thresholds'][cfg['phase']]}
            _,mask=train(cfg,run,data,W/'weights/B3.pt',choices['B3']['state_sha256'],(ids,x,base,target,th))
            masks[run['name']]=np.array([mask[i] for i in range(3000)])
            del target
        for r in (1,2):
            a,b=(masks[f'K{k}{r}'] for k in ('J','S'))
            core.jwrite(OUT/f'pair{r}_admission.json',dict(both=int((a&b).sum()),joint_only=int((a&~b).sum()),
                         specialist_only=int((b&~a).sum()),neither=int((~a&~b).sum())))


@torch.inference_mode()
def dev(cfg):
    assert not (W/'train').exists() and not (W/'u').exists()
    with np.load(W/'dev/wave.npz',allow_pickle=False) as f:
        ids,x=f['id'],f['x']
    if cfg['domain']=='CRLBD':
        x=core.windows(x)
    assert len(ids)==len(set(ids))==(2960 if cfg['domain']=='PNW' else 3000)
    receipt={}
    for arm,choice in cfg['choices'].items():
        path=W/'weights'/f'{arm}.pt'
        model=load(cfg,path).eval().requires_grad_(False)
        assert core.statehash(model)==choice['state_sha256']
        p=core.extract(model,x)
        assert core.statehash(model)==choice['state_sha256']
        dest=OUT/f'{arm}.npz'
        np.savez_compressed(dest,id=ids,**p)
        receipt[arm]=dict(prediction_sha256=core.sha(dest),weight_sha256=core.sha(path))
    core.jwrite(OUT/'dev_receipt.json',dict(records=len(ids),models=receipt))


if __name__=='__main__':
    import json
    config=json.loads((W/'config.json').read_bytes())
    support_checks(config)
    core.configure(2026120310)
    {'preflight':preflight,'teacher':teachers,'student':students,'dev':dev}[sys.argv[1]](config)
