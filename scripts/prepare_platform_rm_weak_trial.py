"""Explicit weak-label experiment: official > generated, both model-provisionally valid."""
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

BASE=Path('data/processed/reward/platform_rm_pilot_20261022')
OUT=Path('data/processed/reward/platform_rm_weak_trial_20261023')


def read(p):return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def norm(s):return re.sub(r'\W+','',unicodedata.normalize('NFKC',s).casefold())
def write(p,rs):p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8')


def main():
 if OUT.exists():raise ValueError('Use a fresh experiment output directory')
 works={w['work_id']:w for w in read(BASE/'works.jsonl')}
 candidates=read(BASE/'review_prep/candidates.jsonl')
 gate_rows=list(csv.DictReader((BASE/'validity_assist/results/model_validity_review.csv').open(encoding='utf-8-sig',newline='')))
 gate={(r['work_id'],r['candidate_title']):r['provisional_validity'] for r in gate_rows}
 by_work=defaultdict(list)
 for c in candidates:by_work[c['work_id']].append(c)
 pairs=[]; excluded=[]
 for wid,cs in sorted(by_work.items()):
  w=works[wid]; official=next(c for c in cs if c['source_type']=='official')
  if gate[(wid,official['title'])]!='valid':
   excluded.append({'work_id':wid,'reason':'official_not_provisionally_valid'});continue
  seen=set()
  for c in cs:
   if c['source_type']=='official' or gate[(wid,c['title'])]!='valid':continue
   title=norm(c['title'])
   if title==norm(official['title']) or title in seen:continue
   seen.add(title)
   prompt=('Suggest an English novel title suited to the naming style of the target platform.\n'
           f"Target platform: {w['platform']}\nGenre: {w['genre_original']}\nSynopsis: {w['synopsis']}\nReturn only the title.")
   pid=hashlib.sha256((wid+'|'+c['candidate_id']).encode()).hexdigest()[:24]
   pairs.append({'pair_id':pid,'work_id':wid,'platform':w['platform'],
                 'prompt':prompt,'chosen':official['title'],'rejected':c['title'],
                 'chosen_candidate_id':official['candidate_id'],'rejected_candidate_id':c['candidate_id'],
                 'rejected_generator':c['generator'],'label_source':'weak_official_over_generated',
                 'validity_source':'two_model_provisional_not_human','human_reviewed':False,'rubric_version':None})
 eligible=sorted({r['work_id'] for r in pairs})
 # Group exact-title aliases and near-duplicate synopsis; series/semantic entity review remains pending.
 parent={wid:wid for wid in eligible}
 def find(x):
  while parent[x]!=x:x=parent[x]
  return x
 for i,a in enumerate(eligible):
  for b in eligible[i+1:]:
   wa,wb=works[a],works[b]
   if norm(wa['official_title'])==norm(wb['official_title']) or SequenceMatcher(None,norm(wa['synopsis']),norm(wb['synopsis'])).ratio()>=.9:
    parent[find(b)]=find(a)
 group={wid:find(wid) for wid in eligible}
 groups=defaultdict(list)
 for wid in eligible:groups[group[wid]].append(wid)
 rng=random.Random(20261023); split={}
 for platform in ['webnovel','tapread']:
  gs=sorted(g for g,ids in groups.items() if any(works[w]['platform']==platform for w in ids) and g not in split)
  rng.shuffle(gs); n=max(1,round(.2*len(gs)))
  for i,g in enumerate(gs):split[g]='dev' if i<n else 'train'
 result={'train':[],'dev':[]}
 for r in pairs:
  r['group_id']=group[r['work_id']];r['split']=split[r['group_id']]
  result[r['split']].append(r)
 assert not {r['group_id'] for r in result['train']} & {r['group_id'] for r in result['dev']}
 OUT.mkdir(parents=True)
 for s,rs in result.items():
  write(OUT/f'{s}.jsonl',[{'chosen':[{'role':'user','content':r['prompt']},{'role':'assistant','content':r['chosen']}],
                         'rejected':[{'role':'user','content':r['prompt']},{'role':'assistant','content':r['rejected']}]} for r in rs])
  write(OUT/f'{s}.metadata.jsonl',[{k:v for k,v in r.items() if k not in ['prompt','chosen','rejected']} for r in rs])
 write(OUT/'excluded_works.jsonl',excluded)
 summary={'experiment':'platform_rm_weak_trial_20261023','label_rule':'official > generated; both provisionally valid',
          'rubric_version':None,'uses_codex_trial_preferences':False,'seed':20261023,
          'limitation':'Source discrimination and provisional-validity bias; dev is weak-label development only. Entity/series review incomplete.',
          'splits':{s:{'pairs':len(rs),'works':len({r['work_id'] for r in rs}),
                       'platform_pairs':dict(Counter(r['platform'] for r in rs)),
                       'platform_works':dict(Counter(works[w]['platform'] for w in {r['work_id'] for r in rs}))} for s,rs in result.items()},
          'excluded_works':len(excluded),'input_hashes':{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'works.jsonl',BASE/'review_prep/candidates.jsonl',BASE/'validity_assist/results/model_validity_review.csv']},
          'output_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file()}}
 (OUT/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
