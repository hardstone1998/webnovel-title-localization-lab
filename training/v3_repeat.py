"""Repeat frozen DeepSeek v3 test judgments in an independent response directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import threading
import time
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/webnovel-dimension-scoring"
sys.path[:0] = [str(EXP / "forced_rank"), str(EXP)]
import pilot
import score

ORIGINAL = ROOT / "outputs/deepseek_v3_backfill_2788_20261203"
TEST = ROOT / "data/processed/reward/dimension_v3_split_20261204/works/test.jsonl"
OUT = ROOT / "artifacts/skywork_v3_20261204/repeat"
score.OUT = OUT / "scores"
pilot.OUT = OUT / "ranks"
original_ask = pilot.ask
original_request = score.request_completion
local = threading.local()
stop = threading.Event()
night_only = True

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def request(payload, key, endpoint):
    while night_only and 9 <= datetime.now(timezone(timedelta(hours=8))).hour < 18:
        if stop.wait(30):
            break
    if stop.is_set():
        raise RuntimeError("batch stopped")
    try:
        return original_request(payload, key, endpoint)
    except HTTPError as error:
        if error.code in (401, 402, 403):
            stop.set()
        raise

def audited_ask(key, rule, data, validate):
    payload = dict(model=score.MODEL, temperature=0, thinking={"type":"disabled"},
                   response_format={"type":"json_object"}, max_tokens=3000,
                   messages=[dict(role="system", content=rule), dict(role="user", content=score.pack(data))])
    filename = pilot.digest(score.pack(payload)) + ".json"
    old = read(ORIGINAL / "forced_rank/requests" / filename)
    if local.audit:
        return old["result"]
    result = original_ask(key, rule, data, validate)
    new = read(pilot.OUT / "requests" / filename)
    assert old["response"]["id"] != new["response"]["id"]
    local.meta = dict(original_id=old["response"]["id"], repeat_id=new["response"]["id"],
                      same_messages=old["messages"] == new["messages"], hash=filename[:-5])
    return result

def repeat(job, key, audit):
    number, work, dim, data, direction = job
    name = f"w{number:04}_{dim}"
    local.audit = audit
    if direction:
        name += "_" + direction
        ranking_input = dict(wid=work["work_id"], cards=work["cards"],
                             titles={c["candidate_id"]:c["title"] for c in work["candidates"]})
        result = pilot.rank((key, ranking_input, dim, direction == "reverse"))
        if audit:
            assert result == work["rankings"][dim][direction]
            return
        meta = local.meta
    else:
        old = read(ORIGINAL / "six_dims/responses" / (name + ".json"))
        assert old["work_id"] == work["work_id"] and old["result"] == work["scores"][dim]
        common, rules = score.POLICIES["v3"]
        payload = dict(model=score.MODEL, temperature=0, thinking={"type":"disabled"},
                       response_format={"type":"json_object"}, max_tokens=4500,
                       messages=[dict(role="system", content=common+"\n"+rules[dim]),
                                 dict(role="user", content=score.pack(data))])
        assert pilot.digest(score.pack(payload)) == old["input_hash"]
        if audit:
            return
        new = score.run((name,work,data),key)
        assert old["input_hash"] == new["input_hash"] and old["response_id"] != new["response_id"]
        result = new["result"]
        meta = dict(original_id=old["response_id"], repeat_id=new["response_id"],
                    same_messages=not (old["format_retry"] or new["format_retry"]), hash=old["input_hash"])
    score.save(OUT / "verified" / (name+".json"),dict(work_id=work["work_id"],dimension=dim,
               direction=direction,result=result,**meta))

def jobs():
    pool = read(ORIGINAL / "pool.json")
    test = {w["work_id"]:w for w in map(json.loads,TEST.read_text(encoding="utf8").splitlines())}
    for number, source in enumerate(pool["works"],1):
        if source["work_id"] not in test:
            continue
        work = test.pop(source["work_id"])
        for _,_,data in score.jobs(dict(platform_style=pool["platform_style"],works=[source])):
            dim = data["dimension"]
            if dim not in ("C2","D2"):
                yield number,work,dim,data,""
        for dim in ("C2","D2"):
            for direction in ("forward","reverse"):
                yield number,work,dim,None,direction
    assert not test

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit",action="store_true")
    parser.add_argument("--workers",type=int,default=24)
    parser.add_argument("--daytime",action="store_true")
    args = parser.parse_args()
    night_only = not args.daytime
    pilot.ask = audited_ask
    pilot.request_completion = score.request_completion = request
    tasks = list(jobs())
    assert len(tasks)==3890
    key = pilot.credential() if args.submit else None
    errors = []
    with ThreadPoolExecutor(args.workers) as executor:
        pending = {executor.submit(repeat,j,key,not args.submit):j for j in tasks}
        for n,future in enumerate(as_completed(pending),1):
            try:
                future.result()
            except Exception as exc:
                number,_,dim,_,direction = pending[future]
                errors.append((number,dim,direction,type(exc).__name__,getattr(exc,"code",None)))
                if len(errors)<=5:
                    print(errors[-1],flush=True)
                if stop.is_set() or len(errors)>40:
                    stop.set()
                    for task in pending:
                        task.cancel()
                    break
            if n%50==0:
                print(datetime.now(),n,len(errors),flush=True)
    print("errors",len(errors))
    if errors:
        raise SystemExit(1)
