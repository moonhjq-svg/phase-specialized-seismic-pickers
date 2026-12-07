# Data and access

## Derived study inputs

The Dev NPZ files store integer counts and bootstrap multiplicities. The count axes are evaluation component, architecture (LDR then LEQ), ordered fit pair (T1/1, T1/2, T2/1, T2/2, T3/1, T3/2), student arm (joint then specialist), metric, and statistic (numerator then denominator). The component axis is positional. The draw array contains 2,000 vectors of component multiplicities.

The archived CSV tables carry fit-level differences, conditional intervals, aggregate arrival-transition counts and operating-point curves. Regional rows refer to PNW Historical S and CRLBD Temporal P. The Student comparisons use specialist-source minus phase-matched joint-source. Raw and effective phase endpoints use the same 0.20-s timing tolerance. The effective endpoint additionally requires detection and phase-score thresholding. The matched-noise point estimate integrates each arm's effective-pick rate over the common attainable band and divides by the band width.

## Verification boundary and access

The regional calibrated positive count is a check of archived differences. Independent recalculation of the calibrated regional effective rates and their paired intervals requires the frozen record-level detection and phase scores with picked indices or equivalent replay inputs, reference arrivals, the fixed selection thresholds and the evaluation-component map.

The repository uses derived counts, aggregate curves and result tables. Exact role manifests, raw waveforms, frozen weights and per-record predictions are held separately. At this stage a reviewer access route for the exact scoring inputs is unconfirmed.

- [STEAD source waveforms](https://github.com/smousavi05/STEAD)
- [PNW-ML source data](https://github.com/niyiyu/PNW-ML)
- [CRLBD source data](https://doi.org/10.5281/zenodo.21620238)
