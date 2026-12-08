# Implementation snapshot

The code in `reproducibility/archived_code` records the original model definitions, fitting and adaptation routines, timing objectives, and role-separated scoring. The training design is in `config/run_matrix.csv`. The matrix identifies model family, region, target phase, fitting label subset, training stage, matching teacher roles, training RNG, and sample and update budgets.

| Task | Entry point | Original dependencies and inputs |
| --- | --- | --- |
| Joint and specialist adaptation, joint student learning | `inference_and_adaptation/repeat_fit_worker.py` | CUDA-enabled PyTorch, NumPy and scikit-learn, role-separated fitting, selection, and unlabelled projections, plus the initial checkpoints and role contract |
| Frozen regional forward pass | `evaluation/repeat_frozen_forward.py` | PyTorch and NumPy, frozen model contracts and weights, role mounts, plus h5py and the PNW input adapter for PNW |
| Paired regional scoring and component aggregation | `evaluation/repeat_frozen_score.py`, `component_score.py` and `archived_metrics.py` | NumPy, h5py for the PNW reference projection, custodian adapters, locked predictions, reference arrivals, thresholds and component bindings |

The snapshot preserves the original role mounts and interfaces. The controlled environment also supplies modules such as `archived_custodian`, `archived_score`, `evaluate` and `pnw_input_contract`. The CPU quick start exercises the portable portions with NumPy alone. It establishes the checks documented in [Data and access](DATA.md).

Three machine-specific roots in the original scoring scripts are supplied through `CAGEO_BASELINE_ROOT`, `CAGEO_PNW_RUNTIME_ROOT` and `CAGEO_CRLBD_RUNTIME_ROOT`. These variables apply to the controlled runtime. The CPU scripts resolve their inputs relative to the repository.

## CPU inference example

Install PyTorch 2.11.0 for CPU in a Python 3.10 environment with NumPy 2.x. From the repository root run:

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python reproducibility/example_waveform.py
```

The example generates a three-channel, 12,000-sample waveform at 100 Hz and uses the archived CRLBD window normalization and overlap merge with the LDR model. It prints D/P/S peak scores and zero-based sample indices, detection and phase reporting decisions, and a dual-phase reporting flag. Its fixed random initialization and demonstration thresholds make this an execution example. The outputs measure software behavior on synthetic input.
