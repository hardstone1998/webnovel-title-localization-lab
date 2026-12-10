"""Materialize full C2 and D2 lists using the frozen split prompt builder."""
import sys
from v3_extended import ROOT, DATA, RUN, lines, RANK
sys.path.insert(0,str(ROOT/"experiments/webnovel-dimension-scoring"))
from split_v3 import prompts, pack

if __name__=="__main__":
    target=RUN/"rank_inputs"
    target.mkdir(exist_ok=True)
    for split in ("dev","test"):
        known={(x["work_id"],x["dimension"]):x["prompt"] for x in lines(DATA/"pairs"/(split+".jsonl"))}
        with (target/(split+".jsonl")).open("w",encoding="utf8") as stream:
            for work in lines(DATA/"works"/(split+".jsonl")):
                # Only GM uses platform_style.
                text=prompts(work,"")
                for dim in RANK:
                    key=work["work_id"],dim
                    assert known.get(key,text[dim])==text[dim]
                    print(pack(dict(work_id=key[0],dimension=dim,group_id=work["group_id"],
                                    split=split,prompt=text[dim],candidates=work["candidates"])),file=stream)
