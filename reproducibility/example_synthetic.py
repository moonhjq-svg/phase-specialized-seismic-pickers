"""Exercise the archived window merge and illustrate detection-gated picking."""
from pathlib import Path
import sys

import numpy as np

source = Path(__file__).resolve().parent / "archived_code/inference_and_adaptation"
sys.path.insert(0, str(source))
from contract import merge
from labels import N, STARTS

reference_p = 5999
thresholds = {"d": 0.5, "p": 0.7}
scores = np.zeros((2, len(STARTS), 3, N), dtype=np.float32)
for pair, (candidate_p, detection) in enumerate(((6009, 0.4), (6004, 0.8))):
    scores[pair, 0, 0, 20] = detection
    for index, start in enumerate(STARTS):
        if start <= candidate_p < start + N:
            scores[pair, index, 1, candidate_p - start] = 0.9

merged = merge(scores, scores)
raw = np.abs(merged["pi"] - reference_p) <= 20
effective = raw & (merged["d"] >= thresholds["d"]) & (merged["p"] >= thresholds["p"])
np.testing.assert_array_equal(raw, [True, True])
np.testing.assert_array_equal(effective, [False, True])
print(f"Synthetic event, raw P hits: {raw.tolist()}; effective P hits: {effective.tolist()}.")
