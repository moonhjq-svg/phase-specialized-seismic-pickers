# Phase-specialized knowledge transfer for compact seismic phase pickers

This repository accompanies the study on transferring P- or S-phase specialist supervision into a single joint seismic detector and picker. It includes a CPU verification workflow, derived result data from the study, and an implementation snapshot of the original experiments.

## CPU quick start

Use Python 3.10–3.13 and a clean virtual environment. The verification workflow needs NumPy 2.1.3 and runs on CPU. Run these commands from the repository root.

```sh
python -m venv .venv
# Linux and macOS
source .venv/bin/activate
# Windows PowerShell activation: .venv\Scripts\Activate.ps1
python -m pip install -r reproducibility/requirements-demo.txt
python reproducibility/example_synthetic.py
python reproducibility/recompute.py --output dev_recomputed.csv
python reproducibility/check_fig3_counts.py
```

The synthetic example prints the raw and effective hit decisions for two invented fits. The archive checks verify the following results.

| Check | Inputs | Expected output |
| --- | --- | --- |
| Dev fixed-operating-point contrasts | Derived per-component counts and the original resampling multiplicities | 196 estimates with their 95% component intervals |
| Frozen regional raw target-phase differences | Aggregate repair, damage, both-hit and both-miss counts | 24 pair differences and four group means |
| Frozen regional matched-noise contrasts | Aggregate curves and overlap of the two operating ranges | 24 point contrasts and four group means |
| Figure 3 positive-pair counts | Archived raw and calibrated effective pair differences | Raw 23/24 and calibrated effective 19/24 |

The optional `--output PATH` argument writes the recomputed Dev table. Its `value`, `lo95`, and `hi95` columns are measured in percentage points. The remaining columns identify the region, architecture, endpoint, fitting subset and training stream. A subset and stream of zero identify the six-pair mean.

## Repository contents

- `reproducibility/` contains the CPU scripts, dependency pin and derived Dev counts.
- `evidence/` contains column-selected derived CSV tables. See [data and access](docs/DATA.md) for the definitions and scope of the checks.
- `reproducibility/archived_code/` contains the LDR and LEQ implementation, teacher adaptation and student training workers, evaluation routines, and the design matrix. See the [implementation guide](docs/IMPLEMENTATION.md) for inputs, dependencies and execution constraints.
