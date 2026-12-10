"""QLoRA Bradley-Terry weak-label trial; checkpoints isolated from base weights."""
import argparse
from collections import Counter,defaultdict
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,PeftModel


def read(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--model-dir',type=Path,required=True);parser.add_argument('--data-dir',type=Path,required=True)
 parser.add_argument('--output-dir',type=Path,required=True)
 parser.add_argument('--epochs',type=int,default=1)
 parser.add_argument('--microbatch-pairs',type=int,default=1);args=parser.parse_args()
 if args.epochs<1:parser.error('--epochs must be positive')
 if args.microbatch_pairs<1 or 8%args.microbatch_pairs:parser.error('--microbatch-pairs must divide 8')
 if args.output_dir.exists():raise ValueError('New run directory required')
 args.output_dir.mkdir(parents=True)
 seed=20261023;random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 config={'seed':seed,'epochs':args.epochs,'lr':2e-5,'gradient_accumulation':8,'max_length':768,'rank':8,
         'warmup_steps':3,'lr_schedule':'constant_after_warmup','weight_decay':.01,'max_grad_norm':1.0,
         'microbatch_pairs':args.microbatch_pairs,'label_source':None,'rubric_version':None,'centering_coefficient':.01}
 manifest=json.loads((args.data_dir/'manifest.json').read_text())
 config['label_source']=manifest['label_rule']
 for name,digest in manifest['output_hashes'].items():assert hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest()==digest
 data={s:read(args.data_dir/f'{s}.jsonl') for s in ['train','dev']}
 meta={s:read(args.data_dir/f'{s}.metadata.jsonl') for s in ['train','dev']}
 assert all(len(data[s])==len(meta[s]) for s in data)
 for key in ['work_id','group_id','pair_id']:
  assert not {r[key] for r in meta['train']} & {r[key] for r in meta['dev']}
 tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True);tokenizer.padding_side='right'
 encoded={}
 for s,rows in data.items():
  encoded[s]=[]
  for r in rows:
   assert r['chosen'][0]==r['rejected'][0]
   toks=[tokenizer.apply_chat_template(r[k],tokenize=True) for k in ['chosen','rejected']]
   assert all(len(ids)<=config['max_length'] for ids in toks),'Unexpected overlong sequence'
   encoded[s].append(toks)
 def batch(toks):return tokenizer.pad({'input_ids':toks},padding=True,return_tensors='pt').to('cuda')
 quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['score'])
 def load():
  model=AutoModelForSequenceClassification.from_pretrained(args.model_dir,num_labels=1,
   quantization_config=quant,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',local_files_only=True)
  model.config.use_cache=False
  return prepare_model_for_kbit_training(model,gradient_checkpointing_kwargs={'use_reentrant':False})
 torch.cuda.reset_peak_memory_stats();start=time.monotonic()
 model=get_peft_model(load(),LoraConfig(task_type='SEQ_CLS',r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],
                                      modules_to_save=['score'],lora_dropout=0.0))
 trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
 # Probe the longest training microbatch before any optimizer update.
 longest=sorted(encoded['train'],key=lambda x:max(map(len,x)),reverse=True)[:args.microbatch_pairs]
 model.train()
 probe_rewards=model(**batch([ids for pair in longest for ids in pair])).logits.float().reshape(-1,2)
 probe_loss=torch.nn.functional.softplus(-(probe_rewards[:,0]-probe_rewards[:,1])).mean()
 probe_loss.backward();model.zero_grad(set_to_none=True)
 memory_probe={'pairs':len(longest),'max_tokens':max(len(ids) for pair in longest for ids in pair),
               'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2}
 del probe_rewards,probe_loss,longest;gc.collect();torch.cuda.empty_cache()
 print(json.dumps({'phase':'memory_probe','result':memory_probe}),flush=True)
 def evaluate(model,s,swap=False):
  model.eval();rows=[]
  for i,toks in enumerate(encoded[s]):
   if swap:
    entry=data[s][i]; old=meta[s][i]['platform'];new='tapread' if old=='webnovel' else 'webnovel'
    toks=[]
    for k in ['chosen','rejected']:
     messages=[dict(m) for m in entry[k]];messages[0]['content']=messages[0]['content'].replace('Target platform: '+old,'Target platform: '+new)
     toks.append(tokenizer.apply_chat_template(messages,tokenize=True))
   with torch.no_grad():scores=model(**batch(toks)).logits.float().flatten().tolist()
   margin=scores[0]-scores[1]
   rows.append({'pair_id':meta[s][i]['pair_id'],'work_id':meta[s][i]['work_id'],'platform':meta[s][i]['platform'],
                'generator':meta[s][i]['rejected_generator'],'task':meta[s][i].get('task','style_weak'),
                'rejected_validity':meta[s][i].get('rejected_validity','valid'),
                'chosen_reward':scores[0],'rejected_reward':scores[1],
                'margin':margin,'agreement':1.0 if margin>1e-6 else 0.0 if margin< -1e-6 else .5,
                'bt_loss':float(torch.nn.functional.softplus(torch.tensor(-margin)))})
  groups=defaultdict(list)
  for r in rows:groups[r['work_id']].append(r['agreement'])
  metrics={'weak_pair_agreement':sum(r['agreement'] for r in rows)/len(rows),
           'work_macro_agreement':sum(sum(v)/len(v) for v in groups.values())/len(groups),
           'bt_loss':sum(r['bt_loss'] for r in rows)/len(rows),
           'mean_margin':sum(r['margin'] for r in rows)/len(rows),
           'by_platform':{p:sum(r['agreement'] for r in rows if r['platform']==p)/sum(r['platform']==p for r in rows) for p in sorted({r['platform'] for r in rows})},
           'by_generator':{g:sum(r['agreement'] for r in rows if r['generator']==g)/sum(r['generator']==g for r in rows) for g in sorted({r['generator'] for r in rows})}}
  def summarize_subset(rs):
   return {'pairs':len(rs),'agreement':sum(r['agreement'] for r in rs)/len(rs),
           'bt_loss':sum(r['bt_loss'] for r in rs)/len(rs)}
  metrics['by_task']={task:summarize_subset([r for r in rows if r['task']==task]) for task in sorted({r['task'] for r in rows})}
  metrics['by_platform_task']={p:{task:summarize_subset([r for r in rows if r['platform']==p and r['task']==task])
       for task in sorted({r['task'] for r in rows if r['platform']==p})} for p in sorted({r['platform'] for r in rows})}
  metrics['by_rejected_validity']={v:summarize_subset([r for r in rows if r['rejected_validity']==v]) for v in sorted({r['rejected_validity'] for r in rows})}
  return metrics,rows
 before,before_rows=evaluate(model,'dev')
 print(json.dumps({'phase':'before','dev':before}),flush=True)
 counts=Counter(m['work_id'] for m in meta['train']);worksets=defaultdict(set)
 for m in meta['train']:worksets[m['platform']].add(m['work_id'])
 weights=[len(meta['train'])/(len(worksets)*len(worksets[m['platform']])*counts[m['work_id']])*m.get('sample_weight',1.0) for m in meta['train']]
 config['confidence_weighting']='platform/work inverse frequency multiplied by metadata sample_weight; no renormalization'
 optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=config['lr'],weight_decay=.01)
 steps_per_epoch=math.ceil(len(encoded['train'])/config['gradient_accumulation'])
 nsteps=steps_per_epoch*args.epochs;step=0;trace=[];history=[]
 for epoch in range(1,args.epochs+1):
  order=list(range(len(encoded['train'])));random.Random(seed+epoch-1).shuffle(order)
  epoch_losses=[]
  for offset in range(0,len(order),config['gradient_accumulation']):
   chunk=order[offset:offset+config['gradient_accumulation']];model.train();optimizer.zero_grad(set_to_none=True)
   lr=config['lr']*min(1,(step+1)/config['warmup_steps'])
   for group in optimizer.param_groups:group['lr']=lr
   raw=[]
   for micro_offset in range(0,len(chunk),args.microbatch_pairs):
    micro=chunk[micro_offset:micro_offset+args.microbatch_pairs]
    rewards=model(**batch([ids for i in micro for ids in encoded['train'][i]])).logits.float().reshape(-1,2)
    bt=torch.nn.functional.softplus(-(rewards[:,0]-rewards[:,1]))
    center=config['centering_coefficient']*(rewards[:,0]+rewards[:,1]).square()
    loss=((bt+center)*torch.tensor([weights[i] for i in micro],device='cuda')).sum()/len(chunk)
    if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
    loss.backward();raw.extend(bt.detach().tolist())
   grad_norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0,error_if_nonfinite=True)
   optimizer.step();step+=1;epoch_losses.extend(raw)
   row={'epoch':epoch,'step':step,'of':nsteps,'mean_bt_loss':sum(raw)/len(raw),'lr':lr,'grad_norm':float(grad_norm)}
   trace.append(row);print(json.dumps(row),flush=True)
   with (args.output_dir/'training_trace.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  model.zero_grad(set_to_none=True)
  after,after_rows=evaluate(model,'dev')
  checkpoint=args.output_dir/'checkpoints'/f'epoch-{epoch:02d}'/'adapter'
  model.save_pretrained(checkpoint)
  epoch_row={'epoch':epoch,'optimizer_steps':step,'train_online_mean_bt_loss':sum(epoch_losses)/len(epoch_losses),
             'dev':after,'checkpoint':str(checkpoint),'elapsed_seconds':time.monotonic()-start}
  history.append(epoch_row)
  with (args.output_dir/'epoch_history.jsonl').open('a') as f:f.write(json.dumps(epoch_row)+'\n')
  (checkpoint.parent/'dev.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in after_rows))
  print(json.dumps({'phase':'epoch_complete',**epoch_row}),flush=True)
 assert step==nsteps
 model.zero_grad(set_to_none=True)
 train_after,train_after_rows=evaluate(model,'train')
 swapped,swapped_rows=evaluate(model,'dev',swap=True)
 model.save_pretrained(args.output_dir/'adapter');tokenizer.save_pretrained(args.output_dir/'tokenizer')
 peak=torch.cuda.max_memory_reserved()/1024**2
 del optimizer,model,rewards,bt,center,loss;gc.collect();torch.cuda.empty_cache()
 reloaded=PeftModel.from_pretrained(load(),args.output_dir/'adapter');reloaded.eval()
 with torch.no_grad():probe=reloaded(**batch(encoded['dev'][0])).logits.float().flatten().tolist()
 error=max(abs(a-b) for a,b in zip(probe,[after_rows[0]['chosen_reward'],after_rows[0]['rejected_reward']]))
 assert error<1e-3,('Reload mismatch',error)
 result={'status':'completed','config':config,'data_manifest':manifest,'optimizer_steps':step,'epoch_history':history,'dev_before':before,'dev_after':after,
         'dev_swapped_platform_diagnostic':swapped,'platform_swap_mean_abs_margin_change':sum(abs(a['margin']-b['margin']) for a,b in zip(after_rows,swapped_rows))/len(after_rows),
         'reload_max_abs_error':error,'peak_reserved_mib':max(peak,torch.cuda.max_memory_reserved()/1024**2),
         'elapsed_seconds':time.monotonic()-start,'trainable_parameters':trainable_parameters,'train_after':train_after,'memory_probe':memory_probe,
         'limitation':manifest.get('limitation','Weak-label agreement only; no independent human style test.'),
         'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers','peft','bitsandbytes','trl']},
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'adapter_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.output_dir/'adapter').glob('*') if p.is_file()}}
 (args.output_dir/'metrics.json').write_text(json.dumps(result,indent=2))
 for name,rows in [('dev_before',before_rows),('dev_after',after_rows),('dev_swapped',swapped_rows),('train_after',train_after_rows),('training_trace',trace)]:
  (args.output_dir/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
 print(json.dumps({k:v for k,v in result.items() if k!='data_manifest'},indent=2),flush=True)


if __name__=='__main__':main()
