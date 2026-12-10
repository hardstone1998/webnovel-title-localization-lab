"""Audit 17K mapping leads and prepare unlabeled candidate-vs-candidate review."""
import csv,json
from pathlib import Path
from collections import Counter
try:
 from scripts.clean_catalog_reward_data import key,digest,write_jsonl
except ModuleNotFoundError:
 from clean_catalog_reward_data import key,digest,write_jsonl


def main():
 out=Path('artifacts/catalog_synopsis_recovery_v1')
 rows=[json.loads(x) for x in Path('artifacts/catalog_reward_clean_v1/cleaned_records.jsonl').read_text(encoding='utf-8').splitlines()]
 rows=[r for r in rows if r['source']=='17k']
 sources={r['source_id']:r for r in map(json.loads,Path('data/external/official_publisher_catalogs/complete/17k.jsonl').read_text(encoding='utf-8').splitlines())}
 index={}
 for p in map(json.loads,Path('data/processed/novel_pairs/10000/novel_pairs_10000.jsonl').read_text(encoding='utf-8').splitlines()):
  index.setdefault(key(p.get('zh_title','')),[]).append(p)
 leads=[];audit=[];review=[];private=[]
 for r in rows:
  src=sources[r['source_id']]
  found=index.get(key(src['title']),[])
  for p in found:
   same=bool(key(src.get('author',''))) and key(src.get('author',''))==key(p.get('author_zh',''))
   leads.append({'work_id':r['work_id'],'zh_title':src['title'],'author':src.get('author'),
                 'en_title':p.get('en_title'),'mapped_author':p.get('author_zh'),'reference_url':p.get('en_url'),
                 'status':'unverified_official_english_publication' if same else 'rejected_author_mismatch',
                 'may_use_as_official_positive':False})
  audit.append({'work_id':r['work_id'],'source_url':src['source_url'],'title':src['title'],
                'local_match_count':len(found),'official_positive_verified':False,
                'search_scope':'existing_10000_bilingual_collection_title_index; targeted_web_checks_for_leads',
                'action':'candidate_pair_human_review','context_flags':[x for x in r['review_blockers'] if x!='missing_english_anchor']})
  candidates=sorted(r['candidates'],key=lambda c:digest('17k-review-v1'+c['candidate_id']))
  for a,b in zip(candidates[::2],candidates[1::2]):
   pid=digest(r['work_id']+a['candidate_id']+b['candidate_id'])[:24]
   review.append({'pair_id':pid,'source_title':src['title'],'genre':r['context']['genre'],
                  'synopsis':r['context']['synopsis'],'target_market':'English-language web fiction; no verified target platform',
                  'context_flags':'|'.join(audit[-1]['context_flags']),
                  'option_a':a['title'],'option_b':b['title'],'context_sufficient':'',
                  'preference':'','confidence':'','reviewer_id':'','reviewed_at':'','notes':''})
   private.append({'pair_id':pid,'work_id':r['work_id'],'leakage_group':r['leakage_group'],
                   'candidate_a_id':a['candidate_id'],'candidate_b_id':b['candidate_id'],
                   'label_status':'unlabeled_not_training_ready'})
 for name,values in [('17k_local_mapping_leads',leads),('17k_mapping_audit',audit),('17k_review_key.private',private)]:
  path=out/f'{name}.jsonl'
  write_jsonl(path,values)
 path=out/'17k_candidate_pair_review.csv'
 if path.exists():raise ValueError('Will not overwrite existing review sheet')
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
 report={'works':len(rows),'local_title_leads':len(leads),'lead_statuses':dict(Counter(r['status'] for r in leads)),
         'new_verified_official_positives':0,'unlabeled_review_pairs':len(review),
         'context_flagged_works':sum(bool(r['context_flags']) for r in audit),
         'web_search_not_exhaustive':True}
 (out/'17k_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()
