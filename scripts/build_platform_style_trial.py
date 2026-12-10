"""Render explicit Codex development judgments; no model calls and no training export."""
from collections import Counter
import hashlib
import html
import json
import random
from pathlib import Path

BASE = Path('data/processed/reward/platform_rm_pilot_20261022')
OUT = Path('data/processed/reward/platform_style_trial_20261023')
RUBRIC = 'platform-title-style-v0.1'
SOURCE = 'codex_development_nonblind'

# Entries refer to the exact candidate order in the existing pilot, asserted below.
# V = valid; U = uncertain. No original candidate in this small selection has a
# confirmed direct contradiction; two separately marked probes demonstrate invalid.
REVIEWS = {
 'webnovel:12583970906002305': [
 ('V','学者、科技系统均由简介明确支持。'),
 ('V','抓住学生借系统成为学者的主线。'),
 ('V','Zero可表达社会地位起点，不等于断言主角原先愚笨。'),
 ('V','Survival可作贫困处境的宽泛比喻；没有明确新增生存游戏。'),
 ('V','Price是常见代价隐喻，不据此假定新增交易或献祭。'),
 ('V','系统给予学术优势，天赋赠礼的比喻相容。'),
 ('V','简介有成为顶尖学者的夸张目标；Supremacy可作愿景。'),
 ('V','利用系统捷径的双关可成立，措辞歧义属于风格取舍。'),
 ('V','名声、金钱与学术目标均出现；抽象表达相容。')],
 'webnovel:8662546605001405': [
 ('U','固定简介没有交代Mechanic职业；不能借官方身份或已读记忆确认。'),
 ('V','进入游戏并成为NPC的困境与标题相容。'),
 ('V','韩萧穿越由简介直接支持。'),
 ('U','简介只确认回到游戏上线前，不能确认反复循环的Time Loop机制。'),
 ('V','简介直接提出两种现实交会。'),
 ('V','可理解为困在成长过程的抽象隐喻，主要问题是表达模糊。'),
 ('V','Game Changer是游戏语境下的正常双关。'),
 ('V','时间与现实交会的比喻相容，辨识度另评。'),
 ('V','练级和宇宙冒险可支持宽泛成长/混乱意象，未声称具体新机制。')],
 'webnovel:8060642606003005': [
 ('U','孩子与父亲感情线已出现，但固定简介未确认Hidden Marriage这一具体婚姻状态。'),
 ('V','回乡追逐演员梦想与标题相符。'),
 ('V','重返故地追逐表演事业可容纳Comeback，不强解为曾经成名。'),
 ('V','姐姐设计与救助孩子都是明示情节。'),
 ('V','复杂关系与新开端的概括相容。'),
 ('V','第二次机会指重新追求梦想，不必已当过明星。'),
 ('V','回家并救孩子，Hero可作不限定性别的比喻。'),
 ('V','姐妹冲突由简介直接支持。'),
 ('V','家庭与感情纠葛、背叛主题相容。')],
 'tapread:3375': [
 ('V','一次拒绝/背叛之后遇到三名命定伴侣，与简介主轴一致。'),
 ('V','Emma及多重命定关系由简介明确支持。'),
 ('V','伴侣关系的目的可作宽泛悬念，没有具体新增能力或身份。'),
 ('V','背叛和命定关系均明示。'),
 ('V','受伤后重获庇护与希望的情绪概括相容。'),
 ('V','对原伴侣的希望因背叛破灭，与简介相符。'),
 ('V','狼群背景及Hudson欺骗均有依据。'),
 ('V','背叛/拒绝均在简介中出现，不扩大为全族拒绝。'),
 ('V','她与狼群是否互相接纳是简介结尾问题。')],
 'tapread:1022': [
 ('V','进入游戏成为公主由简介支持；冒号空格是轻微排版问题。'),
 ('U','成为龙族公主不等于确认变成龙，也没有证据排除龙形；不足以判直接冲突。'),
 ('V','虚拟世界与龙族公主两项事实均有依据；所有格存在轻微歧义。'),
 ('V','黑洞和公主身份均明示。'),
 ('V','直接概括简介确认的龙族公主身份。'),
 ('U','黑洞发生在游戏内，Space标签也不足以确认外太空场景。'),
 ('V','迷失于陌生游戏处境的宽泛概括可成立。'),
 ('V','系统故障带来危险，警示式标题可相容；泛化是风格问题。'),
 ('V','坠落黑洞/命运转折的双关不必被解读成注定死亡。')],
 'tapread:145': [
 ('V','成为强大剑士是明确成长目标；Venerable可表达成长愿景。'),
 ('V','继承人处境与求道修炼相符，Divine Path未指定他拥有对手神魂。'),
 ('V','失位继承人及剑术意象相容，Forgotten可作处境概括。'),
 ('U','简介是家族继承位争夺，未确认王位；Throne的王权/比喻解读存在实质歧义。'),
 ('V','九道则及因家族背叛而反抗的主轴相容。'),
 ('V','求道则增强实力的困境与标题相符。'),
 ('V','丹田破损直接明示，梦想破碎可作当下困境隐喻，不等于最终放弃。'),
 ('V','家族夺位与背叛可用Blood作亲族隐喻。'),
 ('V','为保地位进行生死决斗符合Dominance的宽泛表述。')]
}

# a, b, common preference, explanation, confidence; platform overrides below.
PAIRS = {
 'webnovel:12583970906002305': [
 (2,6,'A','H/G：学者+系统清楚标识学术系统流；Gift of Genius只留下天赋意象。','medium'),
 (3,5,'A','H/G：从低起点到天才贴合成长主轴；Price of Genius偏向代价议题，简介更突出上升与轻喜剧。','medium'),
 (2,1,'tie','H/D/R取舍：长名增加科技特性，短名更利落；都有学者+系统，优势不足以稳定裁决。','low')],
 'webnovel:8662546605001405': [
 (2,5,'A','H/G：游戏处境比抽象的两种现实更快传达游戏穿越类型，仍未覆盖NPC开服前优势。','medium'),
 (7,8,'A','G/R：Game Changer的游戏双关比Timeless Collision更贴类型，但二者都不够具体，偏好较弱。','low'),
 (1,2,None,'职业Mechanic未在固定简介得到确认，先阻断比较。',None)],
 'webnovel:8060642606003005': [
 (3,5,'A','H/D/R：演员身份和回归处境比泛化的复杂关系/新开始更具体；两者都没有完整表达感情线。','medium'),
 (6,3,'tie','H/R：重追明星梦与演员回归均自然具体，Second Chance和Comeback各有轻微解读空间。','medium'),
 (1,3,None,'Hidden Marriage需要更多语境，不能让官方身份越过有效性。',None)],
 'tapread:3375': [
 (1,2,'A','H/D/R：拒绝到三人倾慕的转折同时交代伤口与关系反差；Emma的人名本身信息较少。','high'),
 (4,8,'tie','H/R：Betrayal and the Bonds of Fate保留命定关系但更泛；Betrayed and Rejected情绪直接却丢失多伴侣反差，各有代价。','medium'),
 (2,9,'A','G/D：Fated Bonds比Path to Acceptance更清楚定位伴侣关系；并非因有Fated就自动胜出。','medium')],
 'tapread:1022': [
 (3,5,'A','H/G：虚拟世界+龙族公主保留双重设定；短名更干净但丢失游戏框架，优势为中等。','medium'),
 (2,5,None,'物种转变尚未确认；与已确认身份的标题不作风格比较。',None),
 (6,4,None,'外太空设定未确认；先补语境。',None)],
 'tapread:145': [
 (1,6,'A','H/G：剑士成长方向比带人名的泛化quest更快交代修仙卖点，不要求武道作品写婚恋。','medium'),
 (5,7,'A','H/D：九道则提供明确目标机制；Broken Dreams虽忠实但更侧重困境，差异不是有效/无效。','medium'),
 (4,9,None,'Throne的核心地位含义待澄清，先阻断比较。',None)]
}

SUMMARIES = {
 'webnovel:12583970906002305':'贫困大学生陆舟获得科技系统，经任务与学术成长走向科学成就；语气包含轻喜剧。',
 'webnovel:8662546605001405':'韩萧穿进熟悉的游戏，成了开服前的NPC，利用前世知识准备迎接玩家；简介未写职业与循环。',
 'webnovel:8060642606003005':'宁夕回乡重追演员梦，与姐姐冲突，救下孩子后住进其家，孩子父亲逐渐爱上她。',
 'tapread:3375':'Emma遭原伴侣背叛后逃离，得到三名命定伴侣庇护，并面临重新接纳关系的选择。',
 'tapread:1022':'女主进入游戏，因故障跌入黑洞，成为龙族公主；物种转变和外太空未获确认。',
 'tapread:145':'叶玄被夺家族继承位，丹田破损，得到宝塔与剑术机会，寻九道则以增强实力并面对决斗。'
}


def read(p):
 return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def write(p, rows):
 p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')


def build():
 OUT.mkdir(parents=True,exist_ok=True)
 works={r['work_id']:r for r in read(BASE/'works.jsonl')}
 assert hashlib.sha256((BASE/'review_prep/candidates.jsonl').read_bytes()).hexdigest()=='dc45e8f8e8da45a9f0ea99438b405ab5e387378e1cab86aee2045a663ad8615c', 'Pilot order/content changed: re-audit manual judgments'
 cs=read(BASE/'review_prep/candidates.jsonl')
 validity=[]; judgments=[]; audits=[]; reports=[]
 common={'rubric_version':RUBRIC,'label_source':SOURCE,'training_ready':False,'human_adjudicated':False}
 rng=random.Random(42)
 for wid, rules in REVIEWS.items():
  w=works[wid]; candidates=[r for r in cs if r['work_id']==wid]
  assert len(candidates)==len(rules)==9
  rows=[]
  for i,(c,(status,reason)) in enumerate(zip(candidates,rules),1):
   r={**common,'review_id':f'{wid}:style-trial:{i}','candidate_id':c['candidate_id'],
      'work_id':wid,'source_platform':w['platform'],'candidate_origin':'existing_pilot',
      'title':c['title'],'validity':'valid' if status=='V' else 'uncertain',
      'evidence':reason,'confidence':'medium' if status=='U' else 'high'}
   rows.append(r);validity.append(r)
   audits.append({'candidate_id':c['candidate_id'],'source_type':c['source_type'],
                  'generator':c['generator'],'work_id':wid})
  work_pairs=[]
  for index,(a,b,pref,reason,confidence) in enumerate(PAIRS[wid],1):
   aa,bb=rows[a-1],rows[b-1]
   assert (pref is not None)==(aa['validity']==bb['validity']=='valid')
   if rng.getrandbits(1):
    aa,bb=bb,aa
    pref={'A':'B','B':'A'}.get(pref,pref)
   for target in ['webnovel','tapread']:
    blocked=pref is None
    thin=(target=='tapread' and wid in ['webnovel:12583970906002305','webnovel:8662546605001405','tapread:1022'])
    label='blocked_validity' if blocked else 'insufficient_context' if thin else pref
    why=reason if blocked or not thin else '该类TapRead学术系统/游戏命名参照不足；通用质量倾向可记录，但暂不冒充平台偏好。'
    r={**common,'judgment_id':f'{wid}:pair:{index}:{target}',
       'work_id':wid,'source_platform':w['platform'],'target_platform':target,
       'candidate_a':aa['candidate_id'],'candidate_b':bb['candidate_id'],
       'title_a':aa['title'],'title_b':bb['title'],
       'validity_a':aa['validity'],'validity_b':bb['validity'],'preference':label,
       'evidence':why,'shared_quality_hint':pref if thin and not blocked else None,
       'insufficiency_scope':'platform_reference' if thin and not blocked else None,
       'confidence':None if blocked or thin else ('medium' if target=='webnovel' and wid=='tapread:3375' and confidence=='high' else confidence)}
    judgments.append(r);work_pairs.append(r)
  reports.append({'work_id':wid,'source_platform':w['platform'],'genre':w['genre_original'],
                  'synopsis':w['synopsis'],'summary_zh':SUMMARIES[wid],
                  'candidates':sorted(rows,key=lambda r:hashlib.sha256(r['review_id'].encode()).hexdigest()),'comparisons':work_pairs})
 # Deliberate contradiction probes are new, distinct from existing candidate errors.
 probes=[('webnovel:12583970906002305','The Billionaire With No System',
          '简介明确写陆舟拥有科技系统；No System直接否定核心事实。','The Scholar\'s System'),
         ('tapread:3375','Her Only Mate Is Hudson',
          '简介明确另有三名命定伴侣；Only Mate Is Hudson与人数和关系事实冲突。','Emma\'s Fated Bonds')]
 probe_rows=[]
 for i,(wid,title,reason,other) in enumerate(probes,1):
  r={**common,'candidate_id':f'controlled-probe-{i}','work_id':wid,'title':title,
     'candidate_origin':'codex_controlled_probe_new_not_in_pilot','validity':'invalid',
     'evidence':reason,'confidence':'high'}
  validity.append(r);probe_rows.append(r)
  other_c=next(x for x in validity if x['work_id']==wid and x['title']==other)
  for target in ['webnovel','tapread']:
   judgments.append({**common,'judgment_id':f'probe-{i}:{target}','work_id':wid,
                     'source_platform':works[wid]['platform'],'target_platform':target,
                     'candidate_a':r['candidate_id'],'candidate_b':other_c['candidate_id'],
                     'title_a':title,'title_b':other,'validity_a':'invalid','validity_b':'valid',
                     'preference':'blocked_validity','evidence':'受控反事实未通过有效性，禁止转成风格偏好负例。',
                     'confidence':None,'shared_quality_hint':None,'insufficiency_scope':None})
  audits.append({'candidate_id':r['candidate_id'],'work_id':wid,'source_type':'controlled_probe',
                 'generator':'codex_development','not_in_original_pilot':True})
 rng.shuffle(validity)
 write(OUT/'candidate_validity.jsonl',validity)
 write(OUT/'style_comparisons.jsonl',judgments)
 write(OUT/'audit_sources.private.jsonl',audits)
 (OUT/'cases.json').write_text(json.dumps({'cases':reports,'controlled_probes':probe_rows},ensure_ascii=False,indent=2),encoding='utf-8')
 E=lambda x:html.escape(str(x))
 body=['<h1>双平台标题风格试标 v0.1</h1><p class="notice">Codex 非盲开发判断；不是独立人工金标签。所有 training_ready=false，未训练。先判有效性，后比较风格；受控反例与原候选分开。</p>',
       '<p>V=有效；U=不确定；blocked_validity=有效性阻断；insufficient_context=平台参照不足。A/B 为下表两侧，不代表来源身份。完整 rubric：docs/platform_title_style_rubric_v0_1.md。</p>',
       '<nav>'+ ' · '.join(f'<a href="#case{i}">{i+1}. {E(r["work_id"])}</a>' for i,r in enumerate(reports))+'</nav>']
 for i,case in enumerate(reports):
  body += [f'<section id="case{i}"><h2>{i+1}. {E(case["work_id"])}</h2><p>{E(case["summary_zh"])}</p>',
           f'<details><summary>固定简介与题材</summary><p>{E(case["genre"])}</p><p>{E(case["synopsis"])}</p></details>',
           '<h3>第一步：逐标题有效性</h3><table><thead><tr><th>标题</th><th>有效性</th><th>证据</th></tr></thead><tbody>']
  for r in case['candidates']:
   body.append(f'<tr><td>{E(r["title"])}</td><td class="{r["validity"]}">{E(r["validity"])}</td><td>{E(r["evidence"])}</td></tr>')
  body.append('</tbody></table><h3>第二步：同一对标题分别评两个目标平台</h3><table><thead><tr><th>A</th><th>B</th><th>目标平台</th><th>偏好</th><th>理由与置信度</th></tr></thead><tbody>')
  for r in case['comparisons']:
   body.append(f'<tr><td>{E(r["title_a"])}</td><td>{E(r["title_b"])}</td><td>{E(r["target_platform"])}</td><td>{E(r["preference"])}</td><td>{E(r["evidence"])} [{E(r["confidence"] or "未作风格裁决")}]</td></tr>')
  body.append('</tbody></table></section>')
 body.append('<h2>另加的两个受控反例（不属于原候选）</h2><table><tr><th>标题</th><th>标签</th><th>证据</th></tr>')
 for r in probe_rows:body.append(f'<tr><td>{E(r["title"])}</td><td>invalid</td><td>{E(r["evidence"])}</td></tr>')
 body.append('</table><p>当前比较主要识别通用的钩子清晰度与信息效率；未证明两个平台必须有不同赢家。薄弱题材保留参照不足，后续应补充跨平台同题材对照及独立盲评。</p>')
 page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>双平台标题风格试标</title><style>body{font:16px/1.65 system-ui;max-width:1250px;margin:32px auto;padding:0 22px;color:#20314b;background:#f6f8fb}table{border-collapse:collapse;width:100%;background:white;margin:16px 0}th,td{padding:10px 12px;border:1px solid #dbe1ea;text-align:left;vertical-align:top}th{background:#e9eef6}section{margin:36px 0}h1,h2,h3{line-height:1.3}.notice{border-left:5px solid #ae7800;background:#fff5d9;padding:16px}.valid{color:#087c53}.uncertain{color:#9a5f00}details{padding:10px;background:#eaf0f7}a{color:#1758a5}</style>'+''.join(body)+'</html>'
 (OUT/'trial_viewer.html').write_text(page,encoding='utf-8')
 summary={**common,'works':len(reports),'existing_candidates':54,'controlled_probes':2,
          'existing_validity':dict(Counter(r['validity'] for r in validity if r['candidate_origin']=='existing_pilot')),
          'judgments_including_blocked':len(judgments),
          'preferences':dict(Counter(r['preference'] for r in judgments)),
          'by_target':{p:dict(Counter(r['preference'] for r in judgments if r['target_platform']==p)) for p in ['webnovel','tapread']},
          'training_pairs_released':0,'source_files':{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'works.jsonl',BASE/'review_prep/candidates.jsonl',Path('docs/platform_title_style_rubric_v0_1.md')]},
          'output_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='summary.json'}}
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
 build()
