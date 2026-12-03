# jhtdb-wind-tda (public release v1.0.0)

Code, frozen protocol (`JHTDB_Wind_TDA_Protocol_v1.0.docx`, `config/protocol_v1.yaml`), dated amendment log (`manuscript/DECISION_LOG.md`, `CHANGELOG.md`) and the hash-verified result archive (`evidence/JHTDB_RESULTS_E0-E6_2026-12-02.zip`, SHA-256 `f2f478c4b07faf89ba22095124b895fa5328a50824c4bffe553c358fdb62a8c6`; per-file checksums inside `SHA256SUMS_results_2026-12-02.txt`) for the manuscript *Persistent-Homology Signatures of Wind-Farm Wake States from Virtual-Sensor Time Series: A Cross-Regime Evaluation on JHTDB-Wind* (X. K. Nguyen, submitted to the International Journal of Fluid Mechanics Research).

Raw JHTDB-Wind velocity data are not redistributed (JHTDB data are under ODC-By); retrieve them with `scripts/query_jhtdb.py`. Licence: MIT (see `LICENSE`). How to cite: see `CITATION.cff`.

---

# JHTDB-Wind TDA full reproducibility pipeline v1.0

This repository implements the frozen sequence from G0 through E6 for:

> Persistent-Homology Signatures of Wind-Farm Wake States from Virtual-Sensor Time Series: Cross-Regime Evaluation on JHTDB-Wind

The code is designed to test incremental and transferable information. It is not designed to make topology win. Null and negative outcomes remain in the result registry.

## Current status

The codebase, frozen configuration, extraction logic, leakage-safe splits, feature registry, statistical tests, eight registered robustness analyses, manuscript template, and synthetic tests are complete. Live execution uses the Giverny 3.6.2 inclusive endpoints confirmed by G0/E0: 3,598.0 s for `nbl_windfarm` and 86,398.0 s for `diurnal_windfarm`.

Do not place usernames, passwords, tokens, or verification codes in notebooks, source files, or chat.

## Required SciServer container

Create a container using **SciServer Essentials 4.0** and mount:

- Turbulence (ceph)
- Turbulence Windfarm (ceph)

Confirm the preinstalled `giverny` version is exactly 3.6.2, then install the analysis packages:

```bash
python -m pip install -r requirements-analysis.txt
```

Local execution uses `requirements.txt`, which pins `givernylocal==3.6.2`.

## One-command execution

After authentication and package setup:

```bash
bash run_sciserver.sh
```

The script enforces this order:

1. E0 live client, endpoint, coordinate, and yaw validation.
2. Neutral retrieval only.
3. G1 physics QC and G2 Ripser/GUDHI cross-check.
4. E1 neutral primary, E2 common support, and E3 neutral depth-matched source selection.
5. Diurnal retrieval only after the neutral gate says `PROCEED`.
6. E4 frozen zero-shot transfer by physical regime.
7. E5 wake-depth interpretation and all eight E6 robustness checks.

If any mandatory gate fails, `set -e` stops the sequence. The pipeline never treats missing evidence as a pass.

Operational amendment LIVE-E0-001 was recorded before E1 because the mounted client rejects the originally assumed final three half-second samples in each dataset. The caches therefore contain 7,197 and 172,797 samples per sensor. Complete 120 s windows number 29 per neutral sensor and 719 per diurnal sensor; each 237-sample tail is retained in the raw cache but excluded from complete-window analysis.

Operational amendment LIVE-E0-002 uses 3,600-sample, 30-minute temporal chunks after a one-shot 24-hour probe returned HTTP 504. Every chunk and every join is checked against the exact 0.5 s time vector. Chunking changes transport only and does not change the retained samples or analysis design.

## Manual stage execution

### 1. G0/E0

```bash
python scripts/jhtdb_e0_runner.py --full-e0 --output-dir results/e0
```

Continue only if `results/e0/e0_gate_report.json` says `PASS`.

### 2. Neutral retrieval and core analysis

```bash
python scripts/query_jhtdb.py \
  --dataset neutral \
  --e0-dir results/e0 \
  --output-dir data/raw \
  --config config/protocol_v1.yaml

python run_all.py neutral
```

The neutral stage freezes split manifests before model fitting. E1 uses row 1 vs row 6. E3 uses the corrected depth-matched row 1 vs row 4 source task.

### 3. Diurnal retrieval and zero-shot analysis

```bash
python scripts/query_jhtdb.py \
  --dataset diurnal \
  --e0-dir results/e0 \
  --neutral-gate results/neutral_core/neutral_gate.json \
  --output-dir data/raw \
  --config config/protocol_v1.yaml

python run_all.py diurnal
```

No diurnal observation fits a scaler, embedding choice, PH transform, PCA step, classifier, or calibration model. The primary yaw threshold is 10 degrees for both front-row turbines. Five-degree and 15-degree thresholds remain registered sensitivities.

### 4. E5-E6

```bash
python run_all.py robustness
```

E6 runs the registered variations for homology dimension, velocity signal, window length, delay, embedding dimension, normalization, sampling interval, and sensor offset. It always reports C, T, and C+T with the logistic model. E1 additionally runs the registered RBF-SVM and random-forest checks unless `--skip-secondary` is used for diagnostics.

## Primary decision thresholds

- H1: delta BA(C+T minus C) at least 0.03 and the 95% cluster-bootstrap lower bound above zero.
- H2: at least 60 matched pairs, absolute SMD below 0.10 for mean u and TIu, topology BA at least 0.55, and group-preserving permutation p below 0.05. Otherwise H2 is `NOT_ESTIMABLE`.
- H3: topology or C+T reduces depth-matched OOD loss relative to C by at least 0.03.

These thresholds affect interpretation, not whether results are retained.

## Leakage controls

- No random row-wise train/test split.
- No overlapping window across folds.
- No test-fitted scaling, embedding, persistence-image bounds, PCA, or model tuning.
- No diurnal influence on the zero-shot source pipeline.
- No topology variables in common-support matching.
- No unregistered feature mining.

## Outputs

- `data/raw/data_manifest.json`: retrieval metadata and hashes.
- `results/environment_manifest.json`: software and runtime record.
- `results/neutral_core`: G1-G2 and E1-E3 evidence.
- `results/diurnal_zero_shot`: E4 predictions, calibration, OOD metrics, and macroblock bootstraps.
- `results/robustness`: E5 and E6.
- `manuscript/AUTO_RESULTS_SUMMARY.md`: generated central results table.
- `manuscript/RESULTS_TEMPLATE.md`: manuscript-safe reporting structure.
- `VALIDATION_REPORT.md`: offline compilation, syntax, and synthetic-test evidence.

Window observations are correlated. The manuscript must report physical sensor counts and cluster definitions and must not describe window count as the number of independent experiments.

## Tests

```bash
python -m unittest discover -s tests -v
```

The synthetic test suite checks exact window counts, crossed split leakage constraints, the classical feature registry, topology transformation, manifest freezing, and the primary model path. Synthetic tests do not substitute for G0, G1, or G2 on JHTDB data.

## Official references

- [JHTDB-Wind datasets](https://turbulence.idies.jhu.edu/datasets/windfarms)
- [Official Giverny repository](https://github.com/sciserver/giverny)
- [Giverny changelog](https://github.com/sciserver/giverny/blob/main/CHANGELOG.md)
- [JHTDB-Wind database paper](https://doi.org/10.5194/wes-10-2821-2025)
- [Diurnal simulation paper](https://doi.org/10.1063/5.0283412)
