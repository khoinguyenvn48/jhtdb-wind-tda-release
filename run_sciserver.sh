#!/usr/bin/env bash
set -euo pipefail

python scripts/jhtdb_e0_runner.py --full-e0 --output-dir results/e0

python scripts/query_jhtdb.py \
  --dataset neutral \
  --e0-dir results/e0 \
  --output-dir data/raw \
  --config config/protocol_v1.yaml

python run_all.py neutral

python scripts/query_jhtdb.py \
  --dataset diurnal \
  --e0-dir results/e0 \
  --neutral-gate results/neutral_core/neutral_gate.json \
  --output-dir data/raw \
  --config config/protocol_v1.yaml

python run_all.py diurnal
python run_all.py robustness

echo "Completed E0-E6. See results/ and manuscript/AUTO_RESULTS_SUMMARY.md"
