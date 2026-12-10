"""Build a standalone, source-blind browser view of provisional validity labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data/processed/reward/platform_rm_pilot_20261022"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=PILOT)
    args = parser.parse_args()
    folder = args.pilot_dir / "validity_assist" / "results"
    with (folder / "model_validity_review.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    audit_path = folder / "codex_joint_invalid_audit.jsonl"
    audit = {row["review_id"]: row for row in
             (json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip())}
    blinded = {row["work_id"]: row for row in
               (json.loads(line) for line in (args.pilot_dir / "validity_assist" / "blind_input.jsonl")
                .read_text(encoding="utf-8").splitlines() if line.strip())}
    if len(rows) != 1080 or summary["titles"] != 1080:
        raise ValueError("Expected a complete 1,080-title review")
    first_model, second_model = summary["models"]
    grouped: dict[str, dict] = {}
    for row in rows:
        group = grouped.setdefault(row["work_id"], {
            "work_id": row["work_id"], "platform": row["platform"],
            "genre": row["genre"], "synopsis": blinded[row["work_id"]]["synopsis"], "titles": [],
        })
        group["titles"].append({
            "review_id": row["review_id"], "title": row["candidate_title"],
            "validity": row["provisional_validity"],
            "needs_review": row["needs_human_review"] == "yes",
            "audit": audit.get(row["review_id"]),
            "judges": [{"model": model, "validity": row[f"{model}_validity"],
                        "confidence": row[f"{model}_confidence"],
                        "error_type": row[f"{model}_error_type"],
                        "evidence": row[f"{model}_evidence"]}
                       for model in (first_model, second_model)],
        })
    if len(grouped) != 120 or any(len(work["titles"]) != 9 for work in grouped.values()):
        raise ValueError("Expected 120 works with nine titles each")
    payload = json.dumps(list(grouped.values()), ensure_ascii=False).replace("<", "\\u003c")
    stats = json.dumps(summary["provisional_validity"], ensure_ascii=False)
    content = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>平台标题有效性逐条审阅</title>
<style>
:root{color-scheme:light dark;font-family:system-ui,"Microsoft YaHei",sans-serif}
body{max-width:1180px;margin:auto;padding:24px;background:Canvas;color:CanvasText;line-height:1.55}
h1{margin:0 0 6px;font-size:1.6rem}h2{font-size:1.2rem;margin:22px 0 8px}p{margin:6px 0 16px}
.muted{color:GrayText}.summary,.controls,.nav{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
.summary span{padding:8px 12px;border:1px solid color-mix(in srgb,CanvasText 18%,transparent);border-radius:8px}
.controls{margin:20px 0}.controls label{display:grid;gap:4px;font-size:.9rem}
input,select,button{font:inherit;padding:7px 10px;min-height:38px;max-width:100%;box-sizing:border-box}
input[type=search]{width:min(360px,85vw)}button{cursor:pointer}.nav{margin:16px 0}
.work{border-top:2px solid color-mix(in srgb,CanvasText 26%,transparent);padding-top:12px}
.synopsis{white-space:pre-wrap;max-width:100ch}.title-row{padding:14px 0;border-top:1px solid color-mix(in srgb,CanvasText 18%,transparent)}
.title-head{display:flex;align-items:baseline;flex-wrap:wrap;gap:10px}.title-head strong{font-size:1.05rem}
.badge{display:inline-block;border-radius:99px;padding:2px 9px;font-size:.82rem;font-weight:650;background:color-mix(in srgb,CanvasText 10%,Canvas)}
.valid{color:#19734b;background:color-mix(in srgb,#29a46c 15%,Canvas)}
.invalid{color:#a52b28;background:color-mix(in srgb,#db4b45 15%,Canvas)}
.uncertain{color:#9a6900;background:color-mix(in srgb,#e4a81d 18%,Canvas)}
@media(prefers-color-scheme:dark){.valid{color:#8de0b8}.invalid{color:#ffaaa5}.uncertain{color:#f2d17b}}
.judges{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin-top:8px}
.judge{font-size:.91rem}.judge b{font-weight:650}.judge p{margin:3px 0}.id{font-size:.78rem;color:GrayText}
@media(max-width:680px){body{padding:14px}.judges{grid-template-columns:1fr}.controls{align-items:stretch}.controls label{width:100%}}
</style>
</head>
<body>
<h1>平台标题有效性逐条审阅</h1>
<p>120 部作品 × 9 个标题。以下是两模型盲评后的<strong>初步判断</strong>；仍需人工复核，不能直接用于奖励模型训练。这里只判断与简介是否相符、英语是否基本可用，不判断平台风格。</p>
<div class="summary" id="totals"></div>
<div class="controls">
 <label>搜索作品、标题或简介<input id="search" type="search" placeholder="输入作品 ID、标题或关键词"></label>
 <label>平台<select id="platform"><option value="all">全部</option><option value="webnovel">WebNovel</option><option value="tapread">TapRead</option></select></label>
 <label>包含状态<select id="status"><option value="all">全部</option><option value="valid">有效</option><option value="invalid">无效</option><option value="uncertain">不确定</option><option value="review">优先人工复核</option></select></label>
</div>
<div class="nav"><button id="previous" type="button">上一部</button><select id="work-select" aria-label="选择作品"></select><button id="next" type="button">下一部</button><span id="position" aria-live="polite"></span></div>
<section class="work" id="work"></section>
<p class="muted">完整逐条记录：<a href="model_validity_review.csv">model_validity_review.csv</a> · 优先复核：<a href="human_review_queue.csv">human_review_queue.csv</a></p>
<script>
const DATA = __DATA__;
const COUNTS = __COUNTS__;
const $ = id => document.getElementById(id);
const labels = {valid:'有效',invalid:'无效',uncertain:'不确定'};
let filtered = DATA, index = 0;
function node(tag, text, className){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(className)e.className=className;return e}
function render(){
 const select=$('work-select');select.replaceChildren();
 filtered.forEach((w,i)=>{const o=node('option',`${i+1}. ${w.work_id} · ${w.genre.split(' | ')[0]}`);o.value=String(i);select.append(o)});
 if(index>=filtered.length)index=Math.max(0,filtered.length-1);
 select.value=String(index);$('previous').disabled=index===0;$('next').disabled=index>=filtered.length-1;
 $('position').textContent=filtered.length?`${index+1} / ${filtered.length} 部作品`:'没有匹配作品';
 const host=$('work');host.replaceChildren();if(!filtered.length)return;
 const w=filtered[index];host.append(node('h2',`${w.work_id} · ${w.platform.toUpperCase()}`));
 host.append(node('div',w.genre,'muted'));host.append(node('p',w.synopsis,'synopsis'));
 w.titles.forEach((t,i)=>{
  const row=node('article',undefined,'title-row');const head=node('div',undefined,'title-head');
  head.append(node('strong',`${i+1}. ${t.title}`));head.append(node('span',`模型初判：${labels[t.validity]||t.validity}`,`badge ${t.validity}`));
  if(t.audit)head.append(node('span',`语境复查：${labels[t.audit.audit_validity]||t.audit.audit_validity}`,`badge ${t.audit.audit_validity}`));
  if(t.needs_review)head.append(node('span','优先复核','badge'));row.append(head);
  row.append(node('div',`评审 ID：${t.review_id}`,'id'));
  const judges=node('div',undefined,'judges');t.judges.forEach(j=>{
   const block=node('div',undefined,'judge');block.append(node('b',`${j.model}：${labels[j.validity]||j.validity} · ${j.confidence}`));
   block.append(node('p',`${j.error_type} · ${j.evidence}`));judges.append(block)
  });row.append(judges);host.append(row)
  if(t.audit)row.append(node('p',`Codex 非盲复查（非训练标签）：${t.audit.reason}`,'judge'));
 });
}
function apply(){
 const q=$('search').value.trim().toLocaleLowerCase(),p=$('platform').value,s=$('status').value;
 filtered=DATA.filter(w=>(p==='all'||w.platform===p)&&
   (!q||[w.work_id,w.genre,w.synopsis,...w.titles.map(t=>t.title)].some(v=>v.toLocaleLowerCase().includes(q)))&&
   (s==='all'||w.titles.some(t=>s==='review'?t.needs_review:t.validity===s)));
 index=0;render()
}
$('totals').replaceChildren(...[['作品',DATA.length],['标题',DATA.length*9],['初步有效',COUNTS.valid||0],['初步无效',COUNTS.invalid||0],['不确定',COUNTS.uncertain||0]].map(([k,v])=>node('span',`${k}：${v}`)));
$('search').addEventListener('input',apply);$('platform').addEventListener('change',apply);$('status').addEventListener('change',apply);
$('previous').addEventListener('click',()=>{index--;render()});$('next').addEventListener('click',()=>{index++;render()});
$('work-select').addEventListener('change',e=>{index=Number(e.target.value);render()});render();
</script>
</body>
</html>
'''
    content = content.replace("__DATA__", payload).replace("__COUNTS__", stats)
    destination = folder / "validity_review_viewer.html"
    destination.write_text(content, encoding="utf-8")
    print(f"Wrote {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
