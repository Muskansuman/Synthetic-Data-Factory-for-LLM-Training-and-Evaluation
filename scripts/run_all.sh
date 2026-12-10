#!/usr/bin/env bash
# Reproduce every result in the README from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
CFG=configs/generation/grounded-qa.yaml
chmod -R u+w data/releases 2>/dev/null || true
rm -rf data/staging/* data/releases/* data/raw/*

python3 -m sdf.cli source build --config $CFG
python3 -m sdf.cli source validate --path data/raw/corpus.jsonl
python3 -m sdf.cli generate --config $CFG
python3 -m sdf.cli validate --config $CFG
python3 -m sdf.cli deduplicate --config $CFG
python3 -m sdf.cli review --config $CFG
python3 -m sdf.cli export --config $CFG
python3 -m sdf.cli verify-release --path data/releases/support-synthetic/0.1.0
python3 -m sdf.cli report --config $CFG
python3 -m sdf.cli analyze-mixture --config $CFG --seeds 10 --results reports/mixture-experiments
python3 -m pytest -q
