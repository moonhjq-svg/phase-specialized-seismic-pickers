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
python reproducibility/check_frozen_diagnostics.py
```

The synthetic example prints the raw and effective hit decisions for two invented fits. The archive checks verify the following results.

| Check | Inputs | Expected output |
| --- | --- | --- |
| Dev fixed-operating-point contrasts | Derived per-component counts and the original resampling multiplicities | 196 estimates with their 95% component intervals |
| Frozen regional raw target-phase differences | Aggregate repair, damage, both-hit and both-miss counts | 24 pair differences and four group means |
| Frozen regional matched-noise contrasts | Aggregate curves and overlap of the two operating ranges | 24 point contrasts and four group means |
| Figure 4 positive-pair counts | Archived raw and calibrated effective pair differences | Raw 23/24 and calibrated effective 19/24 |
| Figure 5 teacher–student transitions | Transition counts and seed-mean summaries | Teacher repair accounts for 5.73% and 8.26% of seed–record pairs and 52.02% and 59.11% of net gains |
| Table 3 Dev factorial | Four arm rates and archived contrasts | Six outcomes for each arm and region with checks of the factorial contrasts |
| Regional dual-phase results (Tables S35–S37) | Per-seed counts and archived intervals | Equal-seed dual-raw and dual-effective rates and specialist-minus-joint differences |

The optional `--output PATH` argument writes the recomputed Dev table. Its `value`, `lo95`, and `hi95` columns are measured in percentage points. The remaining columns identify the region, architecture, endpoint, fitting subset and training stream. A subset and stream of zero identify the six-pair mean.

The legacy script name `check_fig3_counts.py` also applies to Figure 4 in the current manuscript. To render the Figure 5 data with the archived plotting script, install Matplotlib 3.10.0 and run `python reproducibility/draw_teacher_student_transitions.py --out generated/fig5`. It writes PDF, SVG, and PNG audit renderings. The manuscript figure uses the author's vector layout.

To run the LDR architecture on a 120 s synthetic waveform and obtain full-record D/P/S scores and reporting decisions, see the [CPU inference example](docs/IMPLEMENTATION.md#cpu-inference-example).

## Repository contents

- `reproducibility/` contains the CPU scripts, dependency pin and derived Dev counts.
- `evidence/` contains column-selected derived CSV tables. See [data and access](docs/DATA.md) for the definitions and scope of the checks.
- `reproducibility/archived_code/` contains the LDR and LEQ implementation, teacher adaptation and student training workers, evaluation routines, and the design matrix. See the [implementation guide](docs/IMPLEMENTATION.md) for inputs, dependencies and execution constraints.
