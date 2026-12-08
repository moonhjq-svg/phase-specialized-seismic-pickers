# Data and access

## Derived study inputs

The Dev NPZ files store integer counts and bootstrap multiplicities. The count axes are evaluation component, architecture (LDR then LEQ), ordered fit pair (T1/1, T1/2, T2/1, T2/2, T3/1, T3/2), student arm (joint then specialist), metric, and statistic (numerator then denominator). The component axis is positional. The draw array contains 2,000 vectors of component multiplicities.

The archived CSV tables carry fit-level differences, conditional intervals, aggregate arrival-transition counts and operating-point curves. Regional rows refer to PNW Historical S and CRLBD Temporal P. The Student comparisons use specialist-source minus phase-matched joint-source. Raw and effective phase endpoints use the same 0.20-s timing tolerance. The effective endpoint additionally requires detection and phase-score thresholding. The matched-noise point estimate integrates each arm's effective-pick rate over the common attainable band and divides by the band width.

## Verification boundary and access

The regional calibrated positive count is a check of archived differences. Independent recalculation of the calibrated regional effective rates and their paired intervals requires the frozen record-level detection and phase scores with picked indices or equivalent replay inputs, reference arrivals, the fixed selection thresholds and the evaluation-component map.

The public repository uses derived counts, aggregate curves and result tables. For Figure 5, `evidence/frozen_diagnostics/*_transitions.csv` and `*_inheritance.csv` hold the transition and conditional summaries. For Table 3, `factorial_dev.csv` lists the four arms and archived contrasts. The per-seed `*_fixed_metrics.csv` files give the dual-raw and dual-effective numerators and denominators for Tables S35–S37. The reports give equal weight to the three original seeds. Public evidence carries archived interval endpoints for these added results.

The [restricted reviewer scoring record](https://doi.org/10.5281/zenodo.24963053) holds the original frozen regional scoring inputs. The read-only download link is supplied separately to authorized editors and reviewers. A separate controlled scoring addendum has been prepared for the current manuscript and covers the original three-seed LDR analyses, including Figure 5, Table 3 and the joint P/S results. The addendum README describes the replay command and coverage. Both workflows start with frozen scoring inputs. Exact role manifests, study checkpoints and record-level waveform bindings are needed for a waveform-to-paper-result replay.

The original restricted README uses its release-time numbering. Its Figures 3 and 4 correspond to Figures 4 and 6 in the current manuscript. Its Tables 3 and 4 correspond to current Tables 4 and 5.

The [public version 1.0.0 archive](https://doi.org/10.5281/zenodo.24962123) contains the original public verification files. The Figure 5, Table 3 and dual-phase aggregate files in this update postdate that archive.

- [STEAD source waveforms](https://github.com/smousavi05/STEAD)
- [PNW-ML source data](https://github.com/niyiyu/PNW-ML)
- [CRLBD source data](https://doi.org/10.5281/zenodo.21620238)
