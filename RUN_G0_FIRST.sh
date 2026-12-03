#!/usr/bin/env bash
set -euo pipefail
python scripts/jhtdb_e0_runner.py --full-e0 --output-dir results/e0
python - <<'PY'
import json
from pathlib import Path
p=Path('results/e0/e0_gate_report.json')
x=json.loads(p.read_text(encoding='utf-8'))
required={'client_version','neutral_60s_smoke','nbl_windfarm_endpoint','diurnal_windfarm_endpoint','coordinate_force_centroids','diurnal_yaw_label'}
passed={c.get('name') for c in x.get('checks',[]) if c.get('status')=='PASS'}
print('G0/E0 status:',x.get('gate_status'))
print('Missing required PASS checks:',sorted(required-passed))
if x.get('gate_status')!='PASS' or required-passed:
    raise SystemExit('STOP: E1/E2 are not authorized.')
print('All required G0/E0 live checks passed. Neutral extraction may begin.')
PY
