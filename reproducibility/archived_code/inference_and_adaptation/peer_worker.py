"""Apply the archived LDR adaptation contract to either frozen compact peer."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import s_worker as original

WORK = Path('/work')


def load(config, path):
    if config['model'] == 'LEQ':
        from peer_LEQ import LEQNetCodeRecipePeerMT
        model = LEQNetCodeRecipePeerMT()
    else:
        from peer_LFT import LFTNetPaperRecipeBaseline
        model = LFTNetPaperRecipeBaseline()
    # These are hash-locked project checkpoints and can include original run metadata.
    weights = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(weights.get('model', weights.get('model_state_dict', weights)), strict=True)
    assert sum(p.numel() for p in model.parameters()) == config['parameters']
    return model.cuda()


def fit(config):
    assert not any((WORK / role).exists() for role in ('dev', 'u', 'kd', 'test'))
    seed = config['seed']
    phase = config['phase']
    column = 'dps'.index(phase)
    source = WORK / 'source/peer.pt'
    assert original.sha(source) == config['source_sha256']
    for name, digest in config['train_files'].items():
        assert original.sha(original.TRAIN / name) == digest
    assert original.synthetic_sf()['earliest']
    (x, labels, masks), ids, selection, ref, selection_ids = original.phase_data(seed)
    events = ref[:, 0] == 1
    assert len(ids) == len(selection_ids) == 200 and events.sum() == 100 and not set(ids) & set(selection_ids)
    order = original.batches(seed)
    for arm in ('joint', 'specialist'):
        original.configure(seed)
        model = load(config, source)
        initial = original.statehash(model)
        optimizer, scheduler = original.opt_for(model)
        path = original.RESULT / arm
        path.mkdir()
        candidates = []
        order_hash = hashlib.sha256()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with (path / 'updates.jsonl').open('x') as log:
            for step in range(501):
                if step:
                    index = order[step - 1]
                    order_hash.update(ids[index].tobytes())
                    optimizer.zero_grad(set_to_none=True)
                    logits = original.wrapped(model.train(), x[index].flatten(0, 1))
                    assert logits.shape == (3 * len(index), 3, 6000)
                    joint, _, terms, counts = original.losses(logits, labels[index].flatten(0, 1), masks[index].flatten(0, 1))
                    loss = joint if arm == 'joint' else terms[column] / (counts > 0).sum().clamp_min(1)
                    assert torch.isfinite(loss).item()
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                    lr = optimizer.param_groups[0]['lr']
                    optimizer.step()
                    original.record_update(log, dict(step=step, lr=lr, records=len(index), batch_sha256=order_hash.hexdigest(),
                                                     loss=float(loss.detach()), grad=float(norm)))
                if step % 25:
                    continue
                if step:
                    scheduler.step()
                prediction = original.extract(model, selection)
                thresholds = original.thresholds(prediction, ref)
                hits = int((abs(prediction[phase + 'i'][events] - ref[events, column]) <= 20).sum())
                objective = original.selection_objective(prediction, ref, thresholds)
                save = path / f'{step:03}.pt'
                torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()}, step=step, seed=seed), save)
                candidates.append(dict(step=step, hits=hits, thresholds=thresholds, joint_score=list(objective),
                                       weight_sha256=original.sha(save), state_sha256=original.statehash(model)))
                print(config['model'], config['domain'], seed, arm, step, flush=True)
        choice = max(candidates, key=lambda row: (row['hits'], -row['step']))
        b3 = None
        if arm == 'joint':
            for row in candidates[1:]:
                primary, recall = row['joint_score']
                if b3 is None or primary > b3['joint_score'][0] + 1e-6 or (
                    abs(primary - b3['joint_score'][0]) <= 1e-6 and recall > b3['joint_score'][1] + 1e-6
                ):
                    b3 = row
        original.jwrite(path / 'lock.json', dict(initial=initial, candidates=candidates, choice=choice, b3=b3, updates=500,
                       seconds=perf_counter()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated()))


@torch.inference_mode()
def dev(config):
    assert not any((WORK / role).exists() for role in ('train', 'u', 'kd', 'test'))
    path = WORK / 'dev/wave.npz'
    assert original.sha(path) == config['dev_sha256']
    with np.load(path, allow_pickle=False) as data:
        ids, waveform = data['id'], data['x']
    if config['domain'] == 'CRLBD':
        waveform = original.windows(waveform)
    assert len(set(ids)) == (2960 if config['domain'] == 'PNW' else 3000)
    for name, choice in config['weights'].items():
        weights = WORK / 'weights' / (name + '.pt')
        assert original.sha(weights) == choice['weight_sha256']
        model = load(config, weights).eval()
        state = original.statehash(model)
        assert state == choice['state_sha256']
        prediction = original.extract(model, waveform)
        assert state == original.statehash(model)
        dest = original.RESULT / (name + '.npz')
        np.savez_compressed(dest, id=ids, **prediction)
        original.jwrite(dest.with_suffix('.json'), dict(weight_sha256=original.sha(weights), prediction_sha256=original.sha(dest)))


if __name__ == '__main__':
    cfg = json.loads((WORK / 'control.json').read_bytes())
    assert os.environ['SF_DOMAIN'] == cfg['domain']
    original.configure(cfg['seed'])
    {'fit': fit, 'dev': dev}[sys.argv[1]](cfg)
