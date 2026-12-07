"""Formal GPU worker. Only role projections mounted by the supervisor are readable."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch
from torch import nn

from contract import windows, targets, losses, merge, synthetic
from scripts.public_benchmark.models.dilapick_ldr import DILaPickLDR
from metrics import thresholds,selection_objective,counts,f1

TRAIN=Path('/work/train')
RESULT=Path('/work/results')
SOURCE=Path('/work/source')
DEV=Path('/work/dev')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def jwrite(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def configure(seed):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def model(path,device='cuda'):
    m=DILaPickLDR()
    package=torch.load(path,weights_only=path.parent!=SOURCE,map_location='cpu')
    m.load_state_dict(package['model'],strict=True)
    assert sum(p.numel() for p in m.parameters())==43356
    return m.to(device)


def wrapped(m,x):
    z=m(x)
    if isinstance(z,dict):
        return torch.stack([z[k].squeeze(1) if z[k].ndim==3 else z[k] for k in
                            ('detection_logits','p_logits','s_logits')],1)
    return z


def statehash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source(seed):
    return SOURCE/f'LDR_seed{seed}.pt'


def data(seed):
    with np.load(TRAIN/'train.npz',allow_pickle=False) as f:
        ti,si=f[f'Train200_{seed}'],f['Selection200']
        raw=f['x']
        labels=f['lab']
        ids=f['id']
    assert len(ti)==len(si)==200 and len(set(ti)&set(si))==0
    assert labels[ti,0].sum()==labels[si,0].sum()==100
    x=windows(raw[ti])
    sx=windows(raw[si])
    y,mask=targets(labels[ti])
    return ([torch.from_numpy(a).cuda() for a in (x,y,mask)],ids[ti],sx,labels[si],ids[si])


def batches(seed):
    out=[]
    for epoch in range(1,73):
        order=torch.randperm(200,generator=torch.Generator().manual_seed(seed+epoch)).numpy()
        out.extend(order[i:i+32] for i in range(0,200,32))
    return out[:500]


def opt_for(m):
    opt=torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.0001)
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=20,eta_min=1e-5)


def inspect_gradient(z,y,mask):
    j,i,terms,c=losses(z,y,mask)
    gp=torch.autograd.grad(i,z,retain_graph=True)[0]
    expected=torch.autograd.grad(terms[1]/(c>0).sum().clamp_min(1),z,retain_graph=True)[0]
    jg=torch.autograd.grad(j,z,retain_graph=True)[0]
    assert torch.equal(gp[:,1],jg[:,1]) and torch.equal(gp,expected)
    assert not gp[:,[0,2]].count_nonzero()
    assert torch.isfinite(gp).all()
    return j,i,c


def check(seed):
    assert not DEV.exists()
    assert not Path('/data_disk').exists() and not Path('/home').exists() and not Path('/work/workspace').exists()
    configure(seed)
    clock=perf_counter()
    with torch.random.fork_rng():
        m=model(source(seed))
        initial=statehash(m)
        opt,sch=opt_for(m)
        assert not opt.state and sch.last_epoch==0
        test=torch.arange(36000,dtype=torch.float64,device='cuda').reshape(2,3,6000).div(36000).requires_grad_()
        gold=torch.zeros_like(test)
        mask=torch.ones_like(test)
        inspect_gradient(test,gold,mask)
        mask[:,1]=0
        assert inspect_gradient(test,gold,mask)[1].item()==0
        mask.zero_()
        assert inspect_gradient(test,gold,mask)[0].item()==0
        (x,y,mask),_,sx,sl,si=data(seed)
        ix=batches(seed)[0]
        bn={k:v.detach().clone() for k,v in m.state_dict().items()}
        z=wrapped(m.train(),x[ix].flatten(0,1))
        j,i,c=inspect_gradient(z,y[ix].flatten(0,1),mask[ix].flatten(0,1))
        j.backward()
        ng=nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        m.load_state_dict(bn,strict=True)
        opt.zero_grad(set_to_none=True)
        assert statehash(m)==initial and not opt.state
        chk=RESULT/f'precheck_{seed}.pt'
        torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':sch.state_dict()},chk)
        restored=model(chk)
        assert statehash(restored)==initial
        chk.unlink()
        selection=extract(restored,sx[:8])
        assert np.isfinite(selection['p']).all()
        receipt=dict(seed=seed,source_sha256=sha(source(seed)),state_sha256=initial,optimizer_steps=0,
           real_batch=32,real_windows=96,loss_joint=float(j.detach()),loss_p_only=float(i.detach()),active=c.tolist(),
           clip_norm=float(ng),synthetic=synthetic(),strict_checkpoint_roundtrip=True,bn_restored=True,
           no_dev_mount=True,hidden_filesystem=True,network_namespace=os.readlink('/proc/self/ns/net'),
           cache_writable=os.access('/cache',os.W_OK),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
           cuda=torch.version.cuda,wall_seconds=perf_counter()-clock)
        jwrite(RESULT/f'precheck_{seed}.json',receipt)


@torch.inference_mode()
def extract(m,x):
    m.eval()
    parts=[]
    for start in range(0,len(x),8):
        xx=torch.from_numpy(x[start:start+8]).flatten(0,1).cuda()
        z=wrapped(m,xx)
        shape=(-1,3,3,6000)
        parts.append(merge(z.sigmoid().cpu().numpy().reshape(shape),z.cpu().numpy().reshape(shape)))
    return {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}


def record_update(log,row):
    log.write(json.dumps(row,allow_nan=False)+'\n')
    log.flush()
    os.fsync(log.fileno())


def fit(seed,arm):
    assert not DEV.exists() and (TRAIN/'GO.json').is_file()
    configure(seed)
    bundle=RESULT/f'{seed}_{arm}'
    bundle.mkdir()
    clock=perf_counter()
    (x,y,mask),ids,sx,lab,selid=data(seed)
    m=model(source(seed))
    initial=statehash(m)
    opt,sch=opt_for(m)
    order=batches(seed)
    h=hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    inference_time=0
    with (bundle/'updates.jsonl').open('x') as ledger:
        for step in range(501):
            if perf_counter()-clock>=2400:
                raise RuntimeError('Pre-registered arm wall-time cap')
            if step:
                m.train()
                ix=order[step-1]
                h.update(ids[ix].tobytes())
                opt.zero_grad(set_to_none=True)
                z=wrapped(m,x[ix].flatten(0,1))
                j,i,terms,c=losses(z,y[ix].flatten(0,1),mask[ix].flatten(0,1))
                objective=j if arm=='J' else i
                assert torch.isfinite(objective).item()
                objective.backward()
                grad=nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                record_update(ledger,dict(step=step,state='begin'))
                opt.step()
                torch.cuda.synchronize()
                record_update(ledger,dict(step=step,state='done',records=len(ix),loss=float(objective.detach()),
                    lr=float(opt.param_groups[0]['lr']),norm=float(grad),terms=terms.detach().tolist(),
                    masks=c.tolist(),p_missing=not bool(c[1]),batch=h.hexdigest()))
            if step%25==0:
                if step:sch.step()
                begin=perf_counter()
                prediction=extract(m,sx)
                inference_time+=perf_counter()-begin
                name=bundle/f'{step:03}'
                np.savez_compressed(name.with_suffix('.npz'),id=selid,lab=lab,**prediction)
                torch.save({'model':{k:v.detach().cpu() for k,v in m.state_dict().items()},'step':step,
                            'seed':seed,'arm':arm},name.with_suffix('.pt'))
                jwrite(name.with_suffix('.json'),dict(step=step,checkpoint=sha(name.with_suffix('.pt')),
                    predictions=sha(name.with_suffix('.npz')),state=statehash(m),batch=h.hexdigest(),
                    lr=float(opt.param_groups[0]['lr'])))
                print(f'{seed} {arm}: {step}/500',flush=True)
    elapsed=perf_counter()-clock
    assert elapsed<2400
    jwrite(bundle/'complete.json',dict(seed=seed,arm=arm,steps=500,wall_s=elapsed,selection_wall_s=inference_time,
      peak_cuda_bytes=torch.cuda.max_memory_allocated(),state_initial=initial,source_sha256=sha(source(seed)),
      presented_records=sum(map(len,order)),selection_windows=21*200*3))


class Composed(nn.Module):
    def __init__(self,base,phase):
        super().__init__()
        self.base=base
        self.phase=phase

    def forward(self,x):
        b=wrapped(self.base,x)
        p=wrapped(self.phase,x)
        return torch.cat((b[:,:1],p[:,1:2],b[:,2:]),1)


def conv_macs(model,x):
    counts={}
    hooks=[]
    for name,layer in model.named_modules():
        if isinstance(layer,nn.Conv1d):
            def count(m,a,z,key=name):
                counts[key]=z.numel()//z.shape[0]*m.kernel_size[0]*m.in_channels//m.groups
            hooks.append(layer.register_forward_hook(count))
    wrapped(model,x)
    for hook in hooks:hook.remove()
    return counts


@torch.inference_mode()
def benchmark(m,x):
    torch.cuda.reset_peak_memory_stats()
    a=conv_macs(m,x[:1])
    for _ in range(5):wrapped(m,x)
    torch.cuda.synchronize()
    samples=[]
    for _ in range(25):
        t=perf_counter()
        wrapped(m,x)
        torch.cuda.synchronize()
        samples.append(perf_counter()-t)
    gpu_peak=torch.cuda.max_memory_allocated()
    m.cpu()
    xc=x[:3].cpu()
    for _ in range(5):wrapped(m,xc)
    cpu=[]
    for _ in range(25):
        t=perf_counter()
        wrapped(m,xc)
        cpu.append(perf_counter()-t)
    m.cuda()
    return dict(parameters=sum(p.numel() for p in m.parameters()),weight_bytes=sum(p.numel()*p.element_size() for p in m.parameters()),
        buffer_bytes=sum(b.numel()*b.element_size() for b in m.buffers()),mac_per_window=sum(a.values()),
        mac_per_record=3*sum(a.values()),conv_detail=a,gpu_wall_seconds=samples,gpu_peak_cuda_bytes=gpu_peak,
        cpu_wall_seconds=cpu,cpu_threads=torch.get_num_threads())


def eval_dev(seed):
    output=Path('/work/devresults')
    configure(seed)
    lock=json.loads((DEV/'selection_lock.json').read_text())['seeds'][str(seed)]
    by_step={}
    for name,c in lock.items():
        path=RESULT/c['checkpoint']
        assert sha(path)==c['weight_sha256']
        if path not in by_step:by_step[path]=model(path).eval()
    native={name:by_step[RESULT/c['checkpoint']] for name,c in lock.items()}
    (xx,_,_),train_ids,_,_,_=data(seed)
    eight=xx[:8].flatten(0,1)
    b3=native['B3']
    proof={}
    cost={}
    for name in ('J','I','S0_composed'):
        composed=Composed(b3,native[name]).eval()
        with torch.inference_mode():
            base=wrapped(b3,eight)[:,[0,2]]
            computed=wrapped(composed,eight)[:,[0,2]]
            assert torch.equal(base,computed)
            proof[name]=dict(record_ids=train_ids[:8].tolist(),
                base_sha256=hashlib.sha256(base.cpu().numpy().tobytes()).hexdigest(),
                composed_sha256=hashlib.sha256(computed.cpu().numpy().tobytes()).hexdigest(),bitwise_equal=True,windows=24)
        if name=='I':cost['dual']=benchmark(composed,eight)
    cost['native']=benchmark(b3,eight)
    assert cost['native']['mac_per_window']==45054000 or round(cost['native']['mac_per_window']/1e6,3)==45.054
    assert cost['dual']['mac_per_window']==2*cost['native']['mac_per_window']
    jwrite(output/f'equivalence_cost_{seed}.json',dict(proof=proof,cost=cost))
    with np.load(DEV/'dev.npz',allow_pickle=False) as f:
        ii=f['Dev']
        dx,di=f['x'][ii],f['id'][ii]
    started=perf_counter()
    result={'id':di}
    predictions={}
    for name,m in native.items():
        if m not in predictions:
            predictions[m]=extract(m,windows(dx))
        pred=predictions[m]
        if name in ('J','I','S0_composed'):
            base=predictions[b3]
            pred={k:(pred[k] if k in ('p','pi') else base[k]) for k in base}
        result.update({name+'_'+k:v for k,v in pred.items()})
    np.savez_compressed(output/f'dev_{seed}.npz',**result)
    jwrite(output/f'dev_cost_{seed}.json',dict(wall_seconds=perf_counter()-started,records=len(di),
         distinct_native_forwards=len(predictions),windows=len(di)*3*len(predictions),used_locked_thresholds=True))


if __name__=='__main__':
    method=sys.argv[1]
    seed=int(sys.argv[2])
    if method=='check':check(seed)
    elif method=='fit':fit(seed,sys.argv[3])
    elif method=='dev':eval_dev(seed)
    else:raise ValueError(method)
