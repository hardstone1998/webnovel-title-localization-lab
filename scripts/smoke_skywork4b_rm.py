"""Synthetic technical check only: no dataset labels or preference training."""
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import RewardConfig, RewardTrainer
from datasets import Dataset

root = Path(__file__).resolve().parent
length = int(os.environ.get('RM_SMOKE_LENGTH','512'))
torch.manual_seed(42)
torch.cuda.reset_peak_memory_stats()
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                          bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                          llm_int8_skip_modules=['score'])


def load():
    return AutoModelForSequenceClassification.from_pretrained(root/'model', num_labels=1,
        quantization_config=quant, torch_dtype=torch.bfloat16, device_map={'': 0},
        attn_implementation='sdpa')


tokenizer = AutoTokenizer.from_pretrained(root/'model')
model = load()
messages = [{'role': 'user', 'content': 'Suggest an English fantasy novel title. A student discovers a hidden city.'},
            {'role': 'assistant', 'content': 'The Hidden City'}]
tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_tensors='pt', return_dict=True).to('cuda')
with torch.no_grad():
    original = model(**tokens).logits.float().item()
model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={'use_reentrant':False})
model = get_peft_model(model, LoraConfig(task_type='SEQ_CLS', r=8, lora_alpha=16,
    target_modules=['q_proj','v_proj'], modules_to_save=['score'], lora_dropout=0.0))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
model.train()
# Backward compatibility check without any optimizer step or preference label.
stress_ids = tokens['input_ids'].repeat(1, length // tokens['input_ids'].shape[1] + 1)[:, :length]
stress = {'input_ids': stress_ids, 'attention_mask': torch.ones_like(stress_ids)}
stress_other = stress_ids.clone()
stress_other[:, -4:] = tokens['input_ids'][:, :4]
pair_inputs = {'input_ids':torch.cat([stress_ids,stress_other]),
               'attention_mask':torch.ones((2,length),device='cuda',dtype=torch.long)}
pair_rewards = model(**pair_inputs).logits.float().flatten()
loss = torch.nn.functional.softplus(-(pair_rewards[0]-pair_rewards[1]))
assert torch.isfinite(loss)
loss.backward()
grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
assert grads and all(torch.isfinite(g).all() for g in grads)
assert any(torch.count_nonzero(g) for g in grads)
model.zero_grad(set_to_none=True)
model.eval()
with torch.no_grad():
    before = model(**tokens).logits.float().item()
model.save_pretrained(root/'smoke_adapter_UNTRAINED')
peak = torch.cuda.max_memory_reserved()
del loss, pair_rewards, grads
del model
gc.collect()
torch.cuda.empty_cache()
model = PeftModel.from_pretrained(prepare_model_for_kbit_training(load(),
    gradient_checkpointing_kwargs={'use_reentrant':False}), root/'smoke_adapter_UNTRAINED')
model.eval()
with torch.no_grad():
    after = model(**tokens).logits.float().item()
assert abs(before-after) < 0.1, (before,after)
# Construct trainer and collate a synthetic pair to check the installed API, no train().
other = messages[:-1] + [{'role': 'assistant', 'content': 'A City Beyond the Gate'}]
trainer = RewardTrainer(model=model, processing_class=tokenizer,
    args=RewardConfig(output_dir=str(root/'smoke_trainer'),max_length=length,bf16=True,
                      report_to='none',per_device_train_batch_size=1),
    train_dataset=Dataset.from_list([{'chosen':messages,'rejected':other}]))
batch = next(iter(trainer.get_train_dataloader()))
assert batch
result = {'status':'passed','synthetic_only':True,'optimizer_steps':0,
          'backward_sequence_length':length,'backward_pair_batch_size':1,
          'base_score':original,'before_reload':before,'after_reload':after,
          'trainable_parameters':trainable,'peak_reserved_mib':peak/1024**2,
          'gpu':torch.cuda.get_device_name(0),'trainer_constructed':True,
          'versions':{x:importlib.metadata.version(x) for x in
                      ['torch','transformers','trl','peft','accelerate','bitsandbytes','datasets']}}
(root/'smoke_result.json').write_text(json.dumps(result,indent=2))
(root/f'smoke_result_{length}.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
