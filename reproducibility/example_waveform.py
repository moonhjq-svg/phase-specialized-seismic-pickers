"""Run the archived LDR architecture on one synthetic CRLBD-format record."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

ARCHIVE = Path(__file__).resolve().parent / 'archived_code' / 'inference_and_adaptation'
sys.path.insert(0, str(ARCHIVE))

from contract import merge, windows
from labels import L
from scripts.public_benchmark.models.dilapick_ldr import DILaPickLDR


@torch.inference_mode()
def predict(waveform, model, thresholds):
    tiles = windows(waveform[None])[0]
    logits = model(torch.from_numpy(tiles))
    merged = merge(logits.sigmoid().numpy()[None], logits.numpy()[None])
    peaks = {task: {'score': float(merged[task][0]),
                    'sample': int(merged[task + 'i'][0])} for task in 'dps'}
    detected = peaks['d']['score'] >= thresholds['d']
    for phase in 'ps':
        peaks[phase]['reported'] = detected and peaks[phase]['score'] >= thresholds[phase]
    return {'sample_rate_hz': 100, 'peaks': peaks, 'detected': detected,
            'both_phases_reported': peaks['p']['reported'] and peaks['s']['reported']}


def main():
    torch.set_num_threads(1)
    torch.manual_seed(41)
    waveform = np.random.default_rng(41).normal(0, 0.1, (3, L)).astype(np.float32)
    time = np.arange(L) / 100
    for arrival, frequency, channel in ((29, 6, 2), (58, 3, 0)):
        elapsed = time - arrival
        packet = np.exp(-0.5 * (elapsed / 0.35) ** 2)
        waveform[channel] += packet * np.sin(2 * np.pi * frequency * elapsed)
    thresholds = dict(d=0.45, p=0.45, s=0.45)
    result = predict(waveform, DILaPickLDR().eval(), thresholds)
    result['example_thresholds'] = thresholds
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
