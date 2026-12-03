# Changelog

## 2026-11-30 — technical fixes after independent review G-01 (before neutral analysis)
- FIX-A `run_e2_common_support`: test-time propensity uses `matching_variables` (TKE sensitivity crash).
- FIX-B / Amendment LIVE-E2-003 (PI-approved): E2 gate counts >= 60 matched pairs inside every training fold; adds `gate_rule`, `sample_size_pass`, `all_folds_fit`, `minimum_training_pairs_per_fold`, `h2_strong_support`.
- FIX-C `run_e3_e4`: new `grouped_oof_predictions_refit_topology`; topology preprocessing refit per source fold for the OOF baseline.
- FIX-D `crossed_splits`: training windows must end before 2,400 s (no change for primary 120 s windows).
- Tests: `tests/test_fixes_20261130.py`.
- Not changed: hypotheses, thresholds, sensors, windows, seeds, feature registry, models, primary splits.

## 2026-12-01 — FIX-E (G2 cross-check)
- `ph_crosscheck`: drop zero-length intervals (birth == death) on both Ripser and GUDHI before comparing; record their counts. Tolerance unchanged.
- Test: `G2CrosscheckTests.test_fix_e_zero_length_intervals_ignored_real_ripser_gudhi` (real libraries).

## 2026-12-02 — LIVE-E4-004
- New `regime_support()` in pipeline; `run_all.py diurnal` uses it for the primary 10 deg target and the 5/15 deg sensitivities (regimes below minimum excluded and reported, not a global STOP).
- Test: `E4RegimeSupportTests`. Suite 22/22 OK (cloud, Python 3.12.13). Pipeline SHA256 (LF) 26d1aacd…, run_all.py f4eb0673….
