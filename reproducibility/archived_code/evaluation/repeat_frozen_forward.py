"""Role-separated forward pass on one authorized historical cohort and seed."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def read(p):return json.loads(Path(p).read_bytes())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')


@torch.inference_mode()
def run(domain,seed):
    import os
    assert os.environ['SF_DOMAIN']==domain
    import s_worker as core
    if domain=='PNW':
        from pnw_input_contract import make_windows
        import h5py
    assert not any(Path(p).exists() for p in ('/work/train','/work/reference','/work/u','/work/dev','/home','/data_disk'))
    lock=read('/work/contract/frozen_models.json')
    release=read('/work/contract/release.json')
    assert sha('/work/contract/frozen_models.json')==release['lock_sha256']
    rows=[r for r in lock['models'] if (r['domain'],r['seed'])==(domain,seed)]
    audit='/work/contract/role_audit.json'
    assert sha(audit)==release['role_audit_sha256'] and read(audit)['status']=='PASS'
    assert len(rows)==12 and sha(__file__)==release['code_sha256']['evaluate.py']
    core.configure(2026120310)
    models={}; states={}; weight_hash={}
    for r in rows:
        a=r['arm']; path=Path('/work/weights')/(a+'.pt')
        digest=sha(path)
        assert digest==r['weight_sha256']
        if r['model']=='LDR':
            m=core.native(path)
        else:
            from peer_LEQ import LEQNetCodeRecipePeerMT
            m=LEQNetCodeRecipePeerMT()
            state=torch.load(path,map_location='cpu',weights_only=True)
            m.load_state_dict(state.get('model',state.get('model_state_dict',state)),strict=True)
            m=m.cuda()
        models[a]=m.eval().requires_grad_(False)
        states[a]=core.statehash(m)
        assert states[a]==r['state_sha256'], a
        weight_hash[a]=digest
    keys=('d','p','s','pi','si')
    output={a:{k:[] for k in keys} for a in models}; ids=[]; windows=0

    def process(id_block,x):
        nonlocal windows
        assert len(x)==len(id_block) and x.ndim==4
        windows+=x.shape[0]*x.shape[1]*len(models)
        ids.append(id_block)
        for a,m in models.items():
            p=core.extract(m,x)
            assert all(p[k].shape==(len(id_block),) and np.isfinite(p[k]).all() for k in keys)
            for k in keys:output[a][k].append(p[k])

    n=28665 if domain=='PNW' else 63330
    if domain=='PNW':
        projected=read('/work/contract/pnw_projection.json')
        assert projected['count']==n and projected['membership_sha256']==release['pnw_membership_sha256'] and sha('/work/wave/pnw.h5')==projected['projection_sha256']
        with h5py.File('/work/wave/pnw.h5','r') as f:
            assert set(f)=={'id','x'} and f['x'].shape==(n,3,15001)
            for start in range(0,n,128):
                end=min(start+128,n)
                x=np.stack([make_windows(w) for w in f['x'][start:end]])
                process(f['id'][start:end],x)
                if start%4096==0:print(domain,seed,end,n,flush=True)
    else:
        manifest=read('/work/contract/cr_wave.json')
        assert manifest['records']==n
        for num,(name,rec) in enumerate(sorted(manifest['files'].items())):
            file=Path('/work/wave')/name
            assert sha(file)==rec['sha256'] and rec['only']==['id','x']
            with np.load(file,allow_pickle=False) as a:
                assert set(a.files)=={'id','x'} and len(a['id'])==rec['records']
                process(a['id'],core.windows(a['x']))
            if num%8==0:print(domain,seed,num,len(manifest['files']),flush=True)
    order=np.concatenate(ids)
    assert len(order)==len(set(order))==n
    files={}
    for a,arrays in output.items():
        assert states[a]==core.statehash(models[a])
        file=Path('/work/out')/(a+'.npz')
        np.savez_compressed(file,id=order,**{k:np.concatenate(x) for k,x in arrays.items()})
        files[a]=dict(prediction_sha256=sha(file),weight_sha256=weight_hash[a])
    write('/work/out/inference.json',dict(domain=domain,seed=seed,records=n,files=files,forward_windows=windows,
                                            model_state_unchanged=True,reference_mounted=False))


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
