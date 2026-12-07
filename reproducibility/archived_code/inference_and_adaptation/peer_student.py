"""Run the matched student pair after a compact-teacher unit passes the Dev gate."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from peer_worker import WORK, dev, load, original
from labels import L, N, STARTS


def merge(scores):
    return torch.stack([F.pad(scores[:, i], (start, L-start-N), value=-1)
                        for i, start in enumerate(STARTS)]).amax(dim=0)


def time_distribution(scores):
    bins = F.pad(scores, (0, (-L) % 10), value=-1).unflatten(-1, (-1, 10))
    return (bins.amax(dim=-1) / .05).softmax(dim=-1)


def admission(merged, thresholds):
    peak, idx = merged.max(dim=-1)
    return torch.stack([peak[:, i] >= thresholds[task] for i, task in enumerate('dps')] + [idx[:, 1] < idx[:, 2]], dim=1)


def bn_snapshot(model):
    return [buffer.detach().clone() for name, buffer in model.named_buffers()
            if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]


def use_native_eval_lstm(model):
    for layer in model.modules():
        if not isinstance(layer, torch.nn.LSTM):
            continue

        def forward(x, state=None, *, lstm=layer, original_forward=layer.forward):
            if lstm.training or not torch.is_grad_enabled():
                return original_forward(x, state)
            # cuDNN's eval LSTM has no backward pass. Native LSTM keeps eval semantics.
            with torch.backends.cudnn.flags(enabled=False):
                return original_forward(x, state)

        layer.forward = forward


def from_lock(config, arm):
    path = WORK / f'weights/{arm}.pt'
    lock = config['weights'][arm]
    assert original.sha(path) == lock['weight_sha256']
    model = load(config, path)
    assert original.statehash(model) == lock['state_sha256']
    return model


@torch.inference_mode()
def teacher_cache(config, x, column):
    assert x.shape == (3000, 3, 3, N)
    for arm in ('b3', 'joint', 'specialist'):
        model = from_lock(config, arm).eval()
        channels = 3 if arm == 'b3' else 1
        shape = (3000, 3, channels, N)
        cache = np.lib.format.open_memmap(original.RESULT / f'{arm}_u.npy', mode='w+', dtype=np.float32, shape=shape)
        for i in range(0, 3000, 8):
            batch = torch.from_numpy(x[i:i+8].copy()).flatten(0, 1).cuda()
            prediction = original.wrapped(model, batch).sigmoid().reshape(-1, 3, 3, N)
            assert torch.isfinite(prediction).all().item()
            if arm != 'b3':
                prediction = prediction[:, :, column:column+1]
            cache[i:i+len(prediction)] = prediction.cpu().numpy()
        cache.flush()
        assert original.statehash(model) == config['weights'][arm]['state_sha256']
        del model


def fit(config):
    assert not any((WORK / role).exists() for role in ('dev', 'test'))
    seed = config['seed']
    column = 'dps'.index(config['phase'])
    for name, digest in config['files'].items():
        assert original.sha(WORK / name) == digest, name
    ids = np.load(WORK / 'u/id.npy', allow_pickle=False)
    if config['domain'] == 'PNW':
        ux = np.load(WORK / 'u/x.npy', mmap_mode='r', allow_pickle=False)
    else:
        with np.load(WORK / 'u/u.npz', allow_pickle=False) as data:
            assert list(data.files) == ['id', 'x'] and np.array_equal(ids, data['id'])
            ux = original.windows(data['x'])
    assert len(ids) == len(set(ids)) == 3000
    teacher_cache(config, ux, column)
    (x, labels, masks), train_ids, selection, ref, _ = original.phase_data(seed)
    events = ref[:, 0] == 1
    order = original.batches(seed)
    u_order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(20261125+seed)).numpy().reshape(500, 6)
    frozen = np.load(original.RESULT / 'b3_u.npy', mmap_mode='r', allow_pickle=False)
    eligibility = {}
    for arm in ('joint', 'specialist'):
        target_cache = np.load(original.RESULT / f'{arm}_u.npy', mmap_mode='r', allow_pickle=False)
        t = dict(config['weights']['b3']['thresholds'])
        t[config['phase']] = config['weights'][arm]['thresholds'][config['phase']]
        original.configure(seed)
        model = from_lock(config, 'b3')
        use_native_eval_lstm(model)
        probe = torch.from_numpy(ux[:1].copy()).flatten(0, 1).cuda()
        with torch.no_grad():
            model.eval()
            default = original.wrapped(model, probe).sigmoid()
        native = original.wrapped(model, probe).sigmoid().detach()
        torch.testing.assert_close(default, native, rtol=1e-4, atol=2e-5)
        optimizer, scheduler = original.opt_for(model)
        path = original.RESULT / arm
        path.mkdir()
        candidates, gates = [], []
        train_hash, u_hash = hashlib.sha256(), hashlib.sha256()
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with (path / 'updates.jsonl').open('x') as log:
            for step in range(501):
                if step:
                    ix, iu = order[step-1], u_order[step-1]
                    train_hash.update(train_ids[ix].tobytes())
                    u_hash.update(ids[iu].tobytes())
                    optimizer.zero_grad(set_to_none=True)
                    score = original.wrapped(model.train(), x[ix].flatten(0, 1))
                    supervised = original.losses(score, labels[ix].flatten(0, 1), masks[ix].flatten(0, 1))[0]
                    del score
                    soft = frozen[iu].copy()
                    soft[:, :, column:column+1] = target_cache[iu]
                    targets = torch.from_numpy(soft).cuda()
                    before = bn_snapshot(model)
                    pred = original.wrapped(model.eval(), torch.from_numpy(ux[iu]).flatten(0, 1).cuda())
                    assert all(torch.equal(a, b) for a, b in zip(before, bn_snapshot(model)))
                    model.train()
                    dense = F.binary_cross_entropy_with_logits(pred, targets.flatten(0, 1))
                    merged = merge(targets)
                    checks = admission(merged, t)
                    gate = checks.all(dim=1)
                    gates.append(checks.cpu().numpy())
                    student = time_distribution(merge(pred.reshape(-1, 3, 3, N)[:, :, 1:].sigmoid()))
                    teacher = time_distribution(merged[:, 1:])
                    distance = .5*((student+1e-12).sqrt()-(teacher+1e-12).sqrt()).square().sum(dim=-1)
                    timing = .025*(distance.sum(dim=1)*gate).sum()/gate.sum().clamp_min(1)
                    loss = supervised + dense + timing
                    assert torch.isfinite(loss).item()
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                    lr = optimizer.param_groups[0]['lr']
                    optimizer.step()
                    original.record_update(log, dict(step=step, lr=lr, records=len(ix), train_batch_sha256=train_hash.hexdigest(),
                                                     u_batch_sha256=u_hash.hexdigest(), eligible=int(gate.sum()), grad=float(norm),
                                                     supervised=float(supervised.detach()), dense=float(dense.detach()), timing=float(timing.detach())))
                if step % 25:
                    continue
                if step:
                    scheduler.step()
                prediction = original.extract(model, selection)
                hits = int((abs(prediction['pi'][events]-ref[events, 1]) <= 20).sum())
                save = path / f'{step:03}.pt'
                torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()}, step=step, seed=seed), save)
                candidates.append(dict(step=step, hits=hits, thresholds=original.thresholds(prediction, ref),
                                       weight_sha256=original.sha(save), state_sha256=original.statehash(model)))
                print(config['model'], config['domain'], seed, arm, step, flush=True)
        checks = np.concatenate(gates)
        eligibility[arm] = checks.all(axis=1)
        original.jwrite(path / 'lock.json', dict(candidates=candidates, choice=max(candidates, key=lambda r: (r['hits'], -r['step'])),
                       updates=500, thresholds=t, admitted=int(eligibility[arm].sum()), passes_by_term=checks.sum(axis=0).tolist(),
                       seconds=perf_counter()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    a, b = (eligibility[name] for name in ('joint', 'specialist'))
    original.jwrite(original.RESULT / 'eligibility.json', dict(both=int((a&b).sum()), joint_only=int((a&~b).sum()),
                    specialist_only=int((~a&b).sum()), neither=int((~a&~b).sum())))


if __name__ == '__main__':
    config = json.loads((Path('/work') / 'control.json').read_bytes())
    original.configure(config['seed'])
    {'fit': fit, 'dev': dev}[sys.argv[1]](config)
