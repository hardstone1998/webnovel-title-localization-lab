"""Check the full strict-ranking export against the frozen pools and teacher replies."""
import csv
import json
from collections import Counter
from itertools import combinations

import pilot


def main():
    dest = pilot.OUT / "full"
    books = json.loads((dest / "rankings.json").read_text(encoding="utf8"))
    inputs = {w["wid"]:w for w in pilot.sample(full=True)}
    with (dest / "pairs.csv").open(encoding="utf-8-sig",newline="") as handle:
        rows=list(csv.DictReader(handle))
    by_key={(r["work_id"],r["dimension"],r["a"],r["b"]):r for r in rows}
    assert len(inputs)==len(books)==len({w["wid"] for w in books})==1100
    assert len(rows)==len(by_key)==61600
    request_ids=set()
    def from_cache(key,rule,data,validate):
        payload=dict(model=pilot.MODEL,temperature=0,thinking={"type":"disabled"},
                     response_format={"type":"json_object"},max_tokens=3000,
                     messages=[dict(role="system",content=rule),dict(role="user",content=pilot.pack(data))])
        path=pilot.OUT/"requests"/(pilot.digest(pilot.pack(payload))+".json")
        record=json.loads(path.read_text(encoding="utf8"))
        env=record["response"]
        assert env["model"]==pilot.MODEL and env["choices"][0]["finish_reason"]=="stop"
        raw=json.loads(env["choices"][0]["message"]["content"])
        system,user=record["messages"][:2]
        original=payload["messages"][1]["content"]
        assert system==payload["messages"][0] and user["role"]=="user"
        assert user["content"]==original or user["content"].startswith(original+"\n请重新输出并检查：")
        assert raw==record["result"]
        validate(raw)
        request_ids.add(env["id"])
        return raw
    pilot.ask=from_cache
    summary={}
    by_dim={}
    filtered=[]
    for w in books:
        wid=w["wid"]
        assert all(w[k]==v for k,v in inputs[wid].items())
        for cid in w["titles"]:
            assert pilot.evidence((None,w,cid))==w["cards"][cid]
        for dim,ranks in w["rankings"].items():
            wanted=[pilot.rank((None,w,dim,rev)) for rev in [False,True]]
            a,b=ranks["forward"],ranks["reverse"]
            assert [a,b]==wanted
            groups=("all",w["split"],"has_refs" if w["refs"] else "no_refs")
            metrics=Counter(works=1,top1=int(a["order"][0]==b["order"][0]))
            for i,j in combinations(sorted(w["titles"]),2):
                row=by_key[wid,dim,i,j]
                assert row["split"]==w["split"] and row["batch"]==w["batch"]
                directions=[]
                supported=True
                for rank,col in [(a,"forward_winner"),(b,"reverse_winner")]:
                    ix,jx=rank["order"].index(i),rank["order"].index(j)
                    winner=i if ix<jx else j
                    directions.append(winner)
                    assert row[col]==winner
                    supported &= all(e["basis"]=="supported" for e in rank["edges"][min(ix,jx):max(ix,jx)])
                stable=directions[0]==directions[1]
                keep=stable and supported
                assert [int(row[k]) for k in ("stable","evidence_both_orders","usable")]==[stable,supported,keep]
                metrics.update(pairs=1,stable=int(stable),accepted=int(keep))
                metrics[row["v3"]]+=1
                metrics[row["v3"]+"_accepted"]+=int(keep)
                if keep:
                    better=directions[0]
                    worse=j if better==i else i
                    filtered.append(dict(work_id=wid,split=w["split"],dimension=dim,
                        preferred_id=better,preferred_title=w["titles"][better],
                        other_id=worse,other_title=w["titles"][worse],v3=row["v3"]))
            metrics["works_with_accepted"]=int(metrics["accepted"]>0)
            for group in groups:
                by_dim.setdefault(dim,{}).setdefault(group,Counter()).update(metrics)
    with (dest/"supported_preferences.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=filtered[0]);wr.writeheader();wr.writerows(filtered)
    summary.update(books=len(books),unique_requests=len(request_ids),
                   empty_reference_books=sum(not w["refs"] for w in books),
                   cited_cards=sum(c["ref_id"] is not None for w in books for c in w["cards"].values()),
                   metrics=by_dim)
    pilot.save(dest/"audit.json", summary)
    print(pilot.pack(summary))


if __name__=="__main__":
    main()
