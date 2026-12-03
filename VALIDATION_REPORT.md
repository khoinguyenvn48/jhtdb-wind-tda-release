# Validation report

**Date:** 2026-08-24 UTC  
**Bundle:** JHTDB-Wind TDA full reproducibility pipeline v1.0  
**Validation result:** PASS for amended offline code and synthetic-data checks

## Checks completed

- Python compilation passed for `run_all.py`, both scripts, and the pipeline module.
- Shell syntax validation passed for `run_sciserver.sh`.
- Four synthetic integration tests passed after LIVE-E0-001.
- The neutral sensor plan contains 60 physical virtual-sensor locations.
- The diurnal sensor plan contains four physical virtual-sensor locations.
- Primary 120-second windows, final-1,200-second testing, and six held-column folds are asserted by tests.
- Split manifests are written before model fitting and tested for sensor/window leakage.
- The H2 common-support path is tested for both estimable and `NOT_ESTIMABLE` outcomes.
- The corrected neutral row 1 versus row 4 to diurnal row 1 versus row 4 transfer path is tested.
- Few-shot recalibration and both within-diurnal transfer directions execute on synthetic data.
- JSON output rejects non-finite numeric values and serializes them as `null`.
- SciServer's Conda channel does not publish Ripser 0.6.15, so the environment manifest installs that exact version through pip while retaining all frozen version pins.
- The corrected endpoint manifest records 7,197 neutral and 172,797 diurnal native samples per sensor.
- Complete 120-second window counts are 29 per neutral sensor and 719 per diurnal sensor; the final 237 samples in each cache are retained but not used as an incomplete window.
- The neutral retrieval manifest now counts all 60 registered virtual-sensor locations.
- Long velocity retrievals use 3,600-sample chunks. Every chunk shape and time vector is checked before exact concatenation, preventing silent gaps or overlaps.

## Commands used

```bash
python -m py_compile run_all.py scripts/query_jhtdb.py scripts/jhtdb_e0_runner.py src/jhtdb_tda_pipeline.py
bash -n run_sciserver.sh
python -m unittest discover -s tests -v
```

## Boundary of this validation

This report does not yet claim that full E0, G1, G2, or E1-E6 has passed on JHTDB-Wind data. The live runner is fail-closed: it stops if the client version, dataset query, coordinates, yaw semantics, data quality, physics QC, PH cross-implementation check, or later stage gate fails.

## Required live continuation

1. Replace the SciServer source bundle with the amended version.
2. Rerun full E0 and preserve both the initial blocked report and the amended report.
3. Continue through neutral extraction only if E0 passes.
4. Preserve all gate reports, including null, negative, blocked, and `NOT_ESTIMABLE` outcomes.
