"""Single pre-registered CRLBD contract for all execution phases."""
import numpy as np
from labels import N, L, STARTS, window_labels, score_record


def windows(raw):
    assert raw.ndim==3 and raw.shape[1:]==(3,L)
    x=np.stack([raw[:,:,start:start+N] for start in STARTS],axis=1).astype(np.float32)
    spread=x.std(axis=3,keepdims=True)
    assert np.isfinite(x).all() and (spread>0).all()
    return (x-x.mean(axis=3,keepdims=True))/np.maximum(spread,1e-6)


def merge(prob, logits):
    assert prob.ndim==4 and prob.shape[1:]==(3,3,N) and prob.shape==logits.shape
    assert np.isfinite(logits).all() and np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all()
    fused=np.full((len(prob),3,L),-np.inf,dtype=np.float32)
    for tile,start in enumerate(STARTS):
        out=fused[:,:,start:start+N]
        np.maximum(out,prob[:,tile],out=out)
    peaks=fused.argmax(axis=2)
    scores=np.take_along_axis(fused,peaks[:,:,None],axis=2)[:,:,0]
    return {**{k:scores[:,i] for i,k in enumerate('dps')},
            **{k+'i':peaks[:,i] for i,k in enumerate('dps')},
            'z':logits[:,:,0].max(axis=(1,2))}


def targets(lab):
    pairs=[window_labels('event',int(p),int(s)) if e else window_labels('noise') for e,p,s in lab]
    return tuple(np.stack(group) for group in zip(*pairs))


def synthetic():
    from metrics import counts
    assert STARTS==(0,3000,6000) and L==12000
    assert windows(np.tile(np.arange(L),(1,3,1))).shape==(1,3,3,6000)
    checked=0
    for i in (0,2999,3000,5999,6000,8999,9000,11999):
        p=np.zeros((1,3,3,N),np.float32)
        for tile,start in enumerate(STARTS):
            if start<=i<start+N:p[0,tile,1,i-start]=.9
        p[0,2,0,0]=.5
        p[0,2,2,5999]=.8
        a=merge(p,p)
        assert (a['pi'][0],a['si'][0],a['di'][0])==(i,11999,6000)
        assert np.allclose([a['p'][0],a['s'][0],a['d'][0],a['z'][0]],[.9,.8,.5,.5])
        checked+=1
    p[0,0,1,5000]=p[0,2,1,5]=1
    p[0,1,1,2000]=.7
    assert merge(p,p)['pi'][0]==5000
    y,m=window_labels('event',5000,6300)
    assert m[:,:,0].tolist()==[[1,1,0],[1,1,1],[1,0,1]]
    assert np.all(y[0,0,:4900]==0) and np.all(y[0,0,4900:]==1)
    assert np.all(y[2,0,:800]==1) and np.all(y[2,0,800:]==0)
    assert y[0,1,5000]==y[1,1,2000]==1 and y[2,2,300]==1
    assert window_labels('event',0,11999)[1][:,:,0].tolist()==[[1,1,0],[0,0,0],[1,0,1]]
    assert window_labels('noise')[1].all() and not window_labels('noise')[0].any()
    y=np.ones(1,dtype=int)
    for tol in (20,50):
        assert counts(y,np.array([6000+tol]),y,np.array([6000]),1,tol)==(1,0,0)
        assert counts(y,np.array([6001+tol]),y,np.array([6000]),1,tol)==(0,1,1)
    z=score_record('event',5999,6010,np.array([.1,.2,.5]),p[0,:,1],p[0,:,2],{'d':.5,'p':.7,'s':.7},20)
    assert z['d_record_trigger'] and z['phases']['p']['status']=='fp_and_fn'
    return dict(status='PASS',starts=STARTS,boundary_cases=checked,overlap=True,earliest_tie=True,masked=True,
                noise=True,d_max=True,wrong_time_fp_fn=True,tolerances=[20,50])


def losses(z,y,m):
    import torch
    import torch.nn.functional as F
    assert z.shape==y.shape==m.shape and z.shape[1:]==(3,6000)
    raw=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    count=m.sum(dim=(0,2))
    terms=(raw*m).sum(dim=(0,2))/count.clamp_min(1)
    active=(count>0).sum().clamp_min(1)
    return terms.sum()/active,terms[1]/active,terms,count
