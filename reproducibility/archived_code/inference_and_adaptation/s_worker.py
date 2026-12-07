"""One phase-only model entry, using each parent domain's original real input."""
import os,sys
DOMAIN=os.environ['SF_DOMAIN']
if DOMAIN=='PNW':
    import pnw_labels
    sys.modules['labels']=pnw_labels

from base import *
from labels import STARTS,L,N,window_labels
from torch.nn import functional as F

W=Path('/work/weights')
OUT=RESULT
STAGE=Path('/work/data')


def native(p):
    m=DILaPickLDR()
    archive=torch.load(p,map_location='cpu',weights_only=p.parent!=SOURCE and p.name!='B3.pt')
    m.load_state_dict(archive.get('model',archive),strict=True)
    assert sum(x.numel() for x in m.parameters())==43356
    return m.cuda()


def phase_data(seed):
    if DOMAIN=='CRLBD':
        return data(seed)
    with np.load(TRAIN/'train.npz',allow_pickle=False) as a,np.load(TRAIN/'select.npz',allow_pickle=False) as b:
        tx,tl,ti=a['x'],a['lab'],a['id']
        sx,sl,si=b['x'],b['lab'],b['id']
    y,mask=targets(tl)
    return [torch.from_numpy(a).cuda() for a in (tx,y,mask)],ti,sx,sl,si


def s_loss(z,y,m):
    count=m.sum(dim=(0,2))
    raw=F.binary_cross_entropy_with_logits(z[:,2],y[:,2],reduction='none')
    return (raw*m[:,2]).sum()/count[2].clamp_min(1)/(count>0).sum().clamp_min(1),count


def synthetic_sf():
    assert STARTS==((0,4500,9001) if DOMAIN=='PNW' else (0,3000,6000))
    assert L==(15001 if DOMAIN=='PNW' else 12000)
    for i in sorted(set((0,L-1,*STARTS,*(x+5999 for x in STARTS)))):
        q=np.zeros((1,3,3,6000),np.float32)
        for j,t in enumerate(STARTS):
            if t<=i<t+6000:q[0,j,2,i-t]=.9
        q[0,1,0,0]=.4
        r=merge(q,q)
        assert r['si'][0]==i and r['di'][0]==STARTS[1]
    a=np.zeros((1,3,3,6000),np.float32)
    a[0,0,2,10]=a[0,2,2,2]=.9
    assert merge(a,a)['si'][0]==10
    y,m=window_labels('event',0,L-1)
    assert m[0,1,0] and m[2,2,0] and not m[1,1:].any()
    y,m=window_labels('noise')
    assert m.all() and not y.any()
    p=np.ones(1,int)
    for dt in (20,50):
        assert counts(p,np.array([dt]),p,np.zeros(1),.5,dt)==(1,0,0)
        assert counts(p,np.array([dt+1]),p,np.zeros(1),.5,dt)==(0,1,1)
    d=np.array([.5,.49]); s=np.array([.6,.6]);p=np.array([.49,.8])
    assert ((d>=.5)&((p>=.5)|(s>=.5))).tolist()==[True,False]
    return dict(starts=STARTS,L=L,earliest=True,inclusive=True,window_mask=True,D_Q_gate=True,wrong_time_FP_FN=True)


def iso():
    assert not any(q.exists() for q in (Path('/home'),Path('/data_disk'),Path('/work/u'),Path('/work/test')))
    assert not STAGE.exists()
    assert os.access('/cache',os.W_OK)


def check(seed):
    iso()
    configure(seed)
    syn=synthetic_sf()
    (x,y,mask),ids,sx,lab,selid=phase_data(seed)
    with torch.random.fork_rng():
        m=native(source(seed))
        old=statehash(m)
        opt,sch=opt_for(m)
        assert not opt.state and sch.last_epoch==0
        p=extract(m,sx)
        with np.load(W/'J0.npz',allow_pickle=False) as f:
            ids0=f['opaque_ids' if DOMAIN=='PNW' else 'id']
            labs=f['labels' if DOMAIN=='PNW' else 'lab']
            assert np.array_equal(ids0,selid) and np.array_equal(labs,lab)
            for k in p:
                if k in f:assert np.array_equal(f[k],p[k]),k
        saved={k:v.detach().clone() for k,v in m.state_dict().items()}
        first=batches(seed)[0]
        z=wrapped(m.train(),x[first].flatten(0,1))
        a=y[first].flatten(0,1)
        b=mask[first].flatten(0,1)
        one,c=s_loss(z,a,b)
        joint=losses(z,a,b)[0]
        g=torch.autograd.grad(one,z,retain_graph=True)[0]
        j=torch.autograd.grad(joint,z,retain_graph=True)[0]
        torch.testing.assert_close(g[:,2],j[:,2])
        assert not g[:,[0,1]].count_nonzero() and g[:,2].count_nonzero()
        fake=torch.zeros_like(b)
        fake[:,0]=1
        assert s_loss(z,a,fake)[0].item()==0 and not torch.autograd.grad(s_loss(z,a,fake)[0],z,retain_graph=True)[0].count_nonzero()
        one.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        m.load_state_dict(saved,strict=True)
        assert not opt.state and statehash(m)==old
        out=OUT/f'check_{seed}.pt'
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict()),out)
        assert statehash(native(out))==old
        out.unlink()
    jwrite(OUT/f'check_{seed}.json',dict(domain=DOMAIN,seed=seed,updates=0,source_sha256=sha(source(seed)),
       initial_state=old,step0_matches_J_prediction=True,S_grad_matches_joint=True,DP_zero_grad=True,no_S_is_zero=True,
       model_buffer_rng_restored=True,optimizer_constructed=True,clip=float(norm),synthetic=syn,real_record_windows=96,
       cuda=torch.version.cuda,torch=torch.__version__,GPU=torch.cuda.get_device_name()))


def fit(seed):
    iso();configure(seed)
    assert (TRAIN/'GO.json').is_file()
    m=native(source(seed))
    initial=statehash(m)
    opt,sch=opt_for(m)
    (x,y,masks),ids,sx,lab,si=phase_data(seed)
    batches0=batches(seed)
    folder=OUT/f'{seed}_IS';folder.mkdir()
    tick=perf_counter()
    sel_seconds=0.
    h=hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    with (folder/'updates.jsonl').open('x') as log:
        for step in range(501):
            if perf_counter()-tick>=2400:raise TimeoutError('Arm time cap')
            if step:
                ix=batches0[step-1]
                h.update(ids[ix].tobytes())
                opt.zero_grad(set_to_none=True)
                z=wrapped(m.train(),x[ix].flatten(0,1))
                p,c=s_loss(z,y[ix].flatten(0,1),masks[ix].flatten(0,1))
                assert torch.isfinite(p).item()
                p.backward()
                nd=nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                record_update(log,dict(step=step,state='begin'))
                opt.step()
                torch.cuda.synchronize()
                record_update(log,dict(step=step,state='done',loss=float(p.detach()),grad=float(nd),records=len(ix),
                    count=c.tolist(),S_missing=not bool(c[2]),lr=opt.param_groups[0]['lr'],batch=h.hexdigest()))
            if step%25==0:
                if step:sch.step()
                t=perf_counter()
                pp=extract(m,sx);sel_seconds+=perf_counter()-t
                a=folder/f'{step:03}'
                np.savez_compressed(a.with_suffix('.npz'),id=si,lab=lab,**pp)
                torch.save(dict(model={k:v.detach().cpu() for k,v in m.state_dict().items()},step=step,seed=seed),a.with_suffix('.pt'))
                jwrite(a.with_suffix('.json'),dict(step=step,state=statehash(m),checkpoint=sha(a.with_suffix('.pt')),
                    predictions=sha(a.with_suffix('.npz')),batch=h.hexdigest(),lr=opt.param_groups[0]['lr']))
                print(DOMAIN,seed,step,flush=True)
    w=perf_counter()-tick
    assert w<2400
    jwrite(folder/'complete.json',dict(seed=seed,domain=DOMAIN,steps=500,initial=initial,source_sha256=sha(source(seed)),
        wall_s=w,selection_s=sel_seconds,peak_GPU_bytes=torch.cuda.max_memory_allocated(),
        training_windows=3*sum(map(len,batches0)),selection_windows=12600))


class DSfix(nn.Module):
    def __init__(self,base,secondary):
        super().__init__();self.base=base;self.secondary=secondary
    def forward(self,x):
        b=wrapped(self.base,x)
        s=wrapped(self.secondary,x)
        return torch.cat((b[:,:2],s[:,2:3]),1)


@torch.inference_mode()
def evaluate(seed):
    configure(seed)
    assert not (TRAIN/'train.npz').exists() and not Path('/work/u').exists()
    selected=json.loads((STAGE/'lock.json').read_text())[DOMAIN][str(seed)]
    b3=native(W/'B3.pt').eval()
    ss=native(source(seed)).eval()
    with np.load(STAGE/'dev.npz',allow_pickle=False) as p:
        ids=p['id']; lab=p['lab']; x=p['x'] if DOMAIN=='PNW' else windows(p['x'])
    with np.load(STAGE/'bench.npz',allow_pickle=False) as p:
        eight=torch.from_numpy(p['x'] if DOMAIN=='PNW' else windows(p['x'])).flatten(0,1).cuda()
        ids8=p['id']
    refs={'B3':b3,'SS0':DSfix(b3,ss).eval()}
    for name in ('JS','IS','JS_native','Joint_native'):
        item=selected[name]
        p=W/(name+'.pt')
        if name=='IS':p=Path('/work/IS.pt')
        assert sha(p)==item['weight_sha256']
        model0=native(p).eval()
        refs[name]=DSfix(b3,model0).eval() if name in ('JS','IS') else model0
    assert sha(W/'B3.pt')==selected['B3']['weight_sha256']
    initial=statehash(b3)
    result={'id':ids,'lab':lab}
    scores={}
    eq={}
    cost={}
    for name,model1 in refs.items():
        begin=perf_counter()
        y=extract(model1,x)
        scores[name]=y
        t=selected[name]['thresholds']
        if name in ('SS0','JS','IS'):
            p=wrapped(b3,eight)[:,:2]
            q=wrapped(model1,eight)[:,:2]
            assert torch.equal(p,q)
            b=scores['B3']
            assert all(np.array_equal(y[k],b[k]) for k in ('d','di','p','pi','z'))
            for k in ('d','p'):
                assert t[k]==selected['B3']['thresholds'][k] and np.array_equal(y[k]>=t[k],b[k]>=t[k])
            eq[name]=dict(DS_shape=list(p.shape),actual_DP_logits_bitwise=True,DP_dev_scores_peaks_reports_equal=True,
                          bench_logit_sha256=hashlib.sha256(p.cpu().numpy().tobytes()).hexdigest(),D_gate_exact=True)
        result.update({name+'_'+k:v for k,v in y.items()})
        elapsed=perf_counter()-begin
        c=benchmark(model1,eight)
        routes=2 if isinstance(model1,DSfix) else 1
        assert c['parameters']==43356*routes and c['mac_per_window']==45054000*routes
        cost[name]=dict(bench=c,Dev_elapsed_s=elapsed,Dev_model_window_forwards=len(ids)*3*routes)
    assert statehash(b3)==initial and len(eq)==3
    np.savez_compressed(OUT/f'dev_{seed}.npz',**result)
    jwrite(OUT/f'equivalence_{seed}.json',dict(seed=seed,domain=DOMAIN,approved_bench_ids=ids8.tolist(),
          actual_COMPOSED_graphs=eq,cost=cost,parameters=43356,reference_count=len(ids),new_teacher_forwards=0))


if __name__=='__main__':
    phase=sys.argv[1]
    s=int(sys.argv[2])
    {'check':check,'fit':fit,'dev':evaluate}[phase](s)
