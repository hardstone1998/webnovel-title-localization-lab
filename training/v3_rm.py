"""Run from a dedicated directory containing data/ and the pinned Skywork snapshot nearby."""
import json, math, random, sys, time, os
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed
from peft import LoraConfig, get_peft_model, PeftModel

BASE = Path(os.getenv("SKYWORK", "../rm-skywork4b-20261022/model")).resolve()
SEED = 20261204
D = Path("data")
set_seed(SEED)
tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

def records(p):
    with p.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)

def groups(split, mode):
    out = {}
    def add(x, cid, prompt, title, score=None):
        assert x["split"] == split
        key = x["work_id"], x["dimension"]
        g = out.setdefault(key,dict(key=key,group=x["group_id"],prompt=prompt,t={},pairs=[]))
        assert g["group"] == x["group_id"] and prompt == g["prompt"]
        assert g["t"].setdefault(cid,(title,score))[0] == title
        return g
    if mode == "rank_lists":
        for x in records(Path("rank_inputs")/(split+".jsonl")):
            for candidate in x["candidates"]:
                add(x,candidate["candidate_id"],x["prompt"],candidate["title"])
    elif mode != "pair":
        for x in records(D/(split+".jsonl")):
            a,b=x["messages"]
            add(x,x["candidate_id"],a["content"],b["content"],x["score"])
    if mode in ("pair","both"):
        for x in records(D/"pairs"/(split+".jsonl")):
            for side in ("chosen","rejected"):
                g=add(x,x[side+"_id"],x["prompt"],x[side])
            g["pairs"].append((x["chosen_id"],x["rejected_id"],x["score_gap"]))
    for g in out.values():
        g["ids"]=sorted(g["t"])
        g["seq"]=[tok.apply_chat_template([dict(role="user",content=g["prompt"]),
                    dict(role="assistant",content=g["t"][i][0])],tokenize=True,return_dict=False)
                  for i in g["ids"]]
        seq=g["seq"]
        assert max(map(len,seq))<=2048 and all(s[-1]!=tok.pad_token_id for s in seq)
        k=next((i for i,z in enumerate(zip(*seq)) if len(set(z))>1),min(map(len,seq)))-1
        assert k>0
        # Shared prefix followed by isolated causal branches with their original RoPE positions.
        ids,pos,branch,ends=seq[0][:k],list(range(k)),[0]*k,[]
        for j,s in enumerate(seq,1):
            ids.extend(s[k:])
            pos.extend(range(k,len(s)))
            branch.extend([j]*(len(s)-k))
            ends.append(len(ids)-1)
        g["packed"]=ids,pos,branch,ends
        g["n"]=len(ids)
    return list(out.values())

def base():
    m,info=AutoModelForSequenceClassification.from_pretrained(BASE,local_files_only=True,
        torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",
        output_loading_info=True,num_labels=1)
    assert "score.weight" not in info["missing_keys"]
    m.config.pad_token_id=tok.pad_token_id
    m.config.use_cache=False
    return m

def forward(m,gs):
    n=max(g["n"] for g in gs)
    def field(i):
        return torch.tensor([g["packed"][i]+[0]*(n-g["n"]) for g in gs],device="cuda")
    ids,pos,b=map(field,range(3))
    allow=((b[:,:,None]==b[:,None,:]) | (b[:,None,:]==0)).tril()
    mask=torch.zeros_like(allow,dtype=torch.bfloat16).masked_fill_(~allow,float("-inf"))[:,None]
    model=m.get_base_model() if isinstance(m, PeftModel) else m
    h=model.model(input_ids=ids,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state
    pooled=torch.cat([h[j,g["packed"][3]] for j,g in enumerate(gs)])
    return model.score(pooled).float().flatten().split([len(g["ids"]) for g in gs])

def batches(gs,limit=1800):
    batch=[]
    for g in sorted(gs,key=lambda g:g["n"],reverse=True):
        if batch and (len(batch)+1)*batch[0]["n"]>limit:
            yield batch
            batch=[]
        batch.append(g)
    if batch:
        yield batch

@torch.no_grad()
def check(m,gs):
    m.eval()
    # Check ordinary independent inference and branch isolation on dev examples.
    sample=[next(g for g in gs if g["key"][1]==d) for d in sorted({g["key"][1] for g in gs})]
    diffs=[]
    for batch in batches(sample):
        for g,z in zip(batch,forward(m,batch)):
            ref=torch.cat([m(input_ids=torch.tensor([seq],device="cuda")).logits.flatten().float()
                           for seq in g["seq"]])
            diffs.extend((ref-z).abs().tolist())
            ids=g["packed"][0]
            j=g["packed"][3][0]
            old=ids[j]
            ids[j]=42
            alt=forward(m,[g])[0]
            ids[j]=old
            same=forward(m,[g])[0]
            assert torch.equal(alt[1:],same[1:]) and alt[0]!=same[0]
    print("independent vs packed abs mean/max",sum(diffs)/len(diffs),max(diffs))
    assert max(diffs)<0.7

def train(mode):
    dest=Path(mode)
    dest.mkdir(exist_ok=True)
    if (dest/"done").exists(): return
    m=get_peft_model(base(),LoraConfig(task_type="SEQ_CLS",r=8,lora_alpha=16,
        target_modules=["q_proj","v_proj"],modules_to_save=["score"],lora_dropout=0.0))
    m.print_trainable_parameters()
    check(m,groups("dev","both"))
    gs=groups("train",mode)
    random.Random(SEED).shuffle(gs)
    steps=[gs[i:i+8] for i in range(0,len(gs),8)]
    count=lambda g:len(g["pairs"] if mode=="pair" else g["ids"])
    total=sum(map(count,gs))
    assert total==dict(pair=483258,reg=147863)[mode]
    print(mode,len(gs),total,len(steps),max(g["n"] for g in gs))
    params={k:v for k,v in m.named_parameters() if v.requires_grad}
    opt=torch.optim.AdamW(params.values(),lr=2e-5,weight_decay=0.01)
    ck=dest/"resume.pt"
    start=0
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        with torch.no_grad():
            for k,v in params.items(): v.copy_(state["params"][k])
        opt.load_state_dict(state["opt"])
        start=state["step"]
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    m.train()
    t=time.time()
    for step in range(start,len(steps)):
        chunk=steps[step]
        warm=math.ceil(.03*len(steps))
        lr=2e-5*min((step+1)/warm,(len(steps)-step)/(len(steps)-warm))
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        value=0
        for batch in batches(chunk):
            loss=0
            for g,z in zip(batch,forward(m,batch)):
                if mode=="reg":
                    y=z.new_tensor([g["t"][i][1] for i in g["ids"]])
                    loss=loss+((z-(y-5.5)/2)**2).sum()
                else:
                    a,b=zip(*[(g["ids"].index(i),g["ids"].index(j)) for i,j,_ in g["pairs"]])
                    loss=loss+F.softplus(z[list(b)]-z[list(a)]).sum()
            loss=loss/sum(map(count,chunk))
            loss.backward()
            value+=loss.item()
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        n=step+1
        if n<=5 or n%20==0 or n==len(steps):
            print(mode,n,len(steps),"loss",round(value,5),"norm",round(norm.item(),3),
                  "seconds/step",round((time.time()-t)/(n-start),3),"peakMB",torch.cuda.max_memory_allocated()//2**20)
        if n%100==0 or n==len(steps):
            torch.save(dict(params=params,opt=opt.state_dict(),step=n),dest/"tmp.pt")
            (dest/"tmp.pt").replace(ck)
    m.save_pretrained(dest/"adapter")
    (dest/"done").write_text(str(total))

@torch.no_grad()
def predict(mode,split,scope="standard"):
    if mode != "base":
        assert all(Path(k,"done").exists() for k in ("reg","pair"))
    dest=Path(mode,split+("_lists" if scope=="rank_lists" else "")+".jsonl")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists(): return
    m=base() if mode=="base" else PeftModel.from_pretrained(base(),Path(mode,"adapter"))
    m.eval()
    gs=groups(split,"rank_lists" if scope=="rank_lists" else ("reg" if mode=="reg" else "both"))
    check(m,groups("dev","both"))
    with dest.with_suffix(".tmp").open("w") as f:
        for batch in batches(gs):
            for g,z in zip(batch,forward(m,batch)):
                assert torch.isfinite(z).all()
                print(json.dumps([*g["key"],g["group"],dict(zip(g["ids"],z.tolist()))]),file=f)
    dest.with_suffix(".tmp").replace(dest)
    print("predicted",mode,split,len(gs))

if __name__=="__main__":
    if len(sys.argv)==2: train(sys.argv[1])
    else: predict(*sys.argv[1:])
