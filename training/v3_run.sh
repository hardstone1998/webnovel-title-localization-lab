#!/bin/bash
set -euo pipefail
exec 9>run.lock
flock -n 9
trap 'echo $? > status' EXIT
echo running > status
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
p="${PYTHON:-$(realpath ../rm-skywork4b-20261022)/.venv/bin/python}"
echo 'f37c56792c873933870d368b12e48d729ec60ad01289974356441c16e52e36ea  data.zip' | sha256sum -c -
$p -c 'import importlib.metadata as m; print(chr(10).join(sorted(d.name+chr(61)*2+d.version for d in m.distributions())))' > environment.txt
for mode in reg pair; do
  $p v3_rm.py "$mode"
done
for split in dev test; do
  for mode in reg pair; do
    $p v3_rm.py "$mode" "$split"
  done
done
$p v3_report.py
tar czf results.tgz reg/adapter pair/adapter {reg,pair}/{dev,test}.jsonl report environment.txt v3*.py v3_run.sh
sha256sum results.tgz > results.sha256
