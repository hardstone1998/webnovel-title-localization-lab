#!/usr/bin/env bash
# Run on the Qwen/Ollama server after the independent model pull finishes.
set -euo pipefail

PILOT_DIR="${PILOT_DIR:-$HOME/title-lab-deploy/pilot-20261022}"
MODEL="llama3.1:8b-instruct-q4_K_M"
MODEL_DIR="$PILOT_DIR/generated/llama3.1_8b-instruct-q4_K_M"

while [[ ! -f "$PILOT_DIR/llama-pull.exit" ]]; do sleep 30; done
if [[ "$(cat "$PILOT_DIR/llama-pull.exit")" != "0" ]]; then
  echo "Model pull failed; see $PILOT_DIR/llama-pull.log" >&2
  exit 1
fi

generate() {
  python3 "$PILOT_DIR/generate_platform_rm_pilot_titles.py" \
    --input "$PILOT_DIR/works.jsonl" \
    --output-dir "$PILOT_DIR/generated" \
    --base-url http://127.0.0.1:11434 \
    --model "$MODEL" "$@"
}

generate --platform webnovel --limit 2
generate --platform tapread --limit 2
python3 - "$MODEL_DIR" "$PILOT_DIR/works.jsonl" smoke <<'PY'
import json, pathlib, sys
directory, works_path, phase = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
works = [json.loads(line) for line in works_path.read_text(encoding="utf-8").splitlines()]
if phase == "smoke":
    wanted = {next(w["work_id"] for w in works if w["platform"] == platform)
              for platform in ("webnovel", "tapread")}
else:
    wanted = {w["work_id"] for w in works}
records = {}
for path in directory.glob("*.json"):
    record = json.loads(path.read_text(encoding="utf-8"))
    records[record["work_id"]] = record
for work_id in wanted:
    record = records.get(work_id)
    if not record or record.get("status") != "success" or len(record.get("candidates", [])) != 4:
        raise SystemExit(f"{phase} candidate check failed: {work_id}")
print(f"{phase} candidate check passed: {len(wanted)} works", flush=True)
PY

generate
python3 - "$MODEL_DIR" "$PILOT_DIR/works.jsonl" full <<'PY'
import json, pathlib, sys
directory, works_path, phase = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
works = [json.loads(line) for line in works_path.read_text(encoding="utf-8").splitlines()]
expected = {w["work_id"]: w for w in works}
records = [json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("*.json")]
if {r["work_id"] for r in records} != set(expected):
    raise SystemExit("full candidate check failed: work coverage")
for record in records:
    work = expected[record["work_id"]]
    if (record.get("status") != "success" or len(record.get("candidates", [])) != 4
            or record.get("source_synopsis_sha256") != work["synopsis_sha256"]
            or not record.get("ollama_model_digest")):
        raise SystemExit(f"full candidate check failed: {record['work_id']}")
print(f"full candidate check passed: {len(records)} works", flush=True)
PY
