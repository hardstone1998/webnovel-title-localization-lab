"""Train dimension-conditioned Bradley-Terry LoRA and evaluate regression on identical pairs."""

import argparse
import json
from pathlib import Path

from .data import read_verified, sha256
from .pair_score_metrics import calibrate, calibrated_mae, prediction_keys, ranking_metrics
from .prepare_score_pairs import OUTPUT
from .score_prompts import load_full_rubric
from .train_scores import encode


def run(args):
    import gc

    import numpy as np
    import torch
    from peft import PeftModel
    from torch.nn.functional import softplus
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    from .trainer import make_adapter, prepare_base, write_json

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with BF16 support required')
    inventory = json.loads((args.data_dir / 'manifest.json').read_text(encoding='utf-8'))
    if inventory['version'] != 'dimension-score-pairs-v1':
        raise ValueError('Unexpected preference release')
    regression = json.loads((args.regression_run / 'run.json').read_text(encoding='utf-8'))
    if (regression['data'] != inventory['source_manifest'] or regression.get('prompt_profile') != 'full-rubric'
            or regression['mode'] != 'lora' or regression['base_config_sha256'] != sha256(args.model_dir / 'config.json')):
        raise ValueError('Regression reference does not match source data, prompts or base model')
    prompts = load_full_rubric(inventory['source_manifest']['teacher_prompt_hashes'])
    if regression['dimension_prompts'] != prompts:
        raise ValueError('Regression prompts differ')
    splits = ('dev', 'test') if args.complete_comparison else ('train', 'dev', 'test')
    rows = {s: read_verified(args.data_dir, f'{s}.candidates.jsonl', inventory) for s in splits}
    pairs = {s: read_verified(args.data_dir, f'{s}.jsonl', inventory) for s in rows}
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.padding_side = 'right'
    encoded = {s: encode(r, tokenizer, regression['max_length'], prompts=prompts)[0] for s, r in rows.items()}
    keys = {s: prediction_keys(r) for s, r in rows.items()}
    train = []
    if not args.complete_comparison:
        lookup = dict(zip(keys['train'], encoded['train']))
        train = [{'chosen_ids': lookup[p['work_id'], p['chosen_id'], p['dimension']]['input_ids'],
                  'rejected_ids': lookup[p['work_id'], p['rejected_id'], p['dimension']]['input_ids']}
                 for p in pairs['train']]
    padding = DataCollatorWithPadding(tokenizer)

    def collate(items):
        if 'chosen_ids' not in items[0]:
            return padding(items)
        batch = padding([{'input_ids': item[k]} for item in items for k in ('chosen_ids','rejected_ids')])
        batch['is_pair_batch'] = True
        return batch

    class PairTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if inputs.pop('is_pair_batch', False):
                outputs = model(**inputs)
                scores = outputs.logits.float().reshape(-1, 2)
                loss = softplus(-(scores[:, 0] - scores[:, 1])).mean()
                return (loss, outputs) if return_outputs else loss
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)

    class SaveProgress(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if not smoke and state.global_step % 100 == 0:
                control.should_save = True
            return control

    set_seed(20261108)
    output = args.output_dir.resolve()
    if not args.complete_comparison:
        output.mkdir(parents=True, exist_ok=args.resume_from_checkpoint is not None)
    smoke = args.max_steps > 0
    settings = TrainingArguments(
        output_dir=str(output/'checkpoints'), per_device_train_batch_size=1,
        gradient_accumulation_steps=8, per_device_eval_batch_size=1,
        num_train_epochs=2, max_steps=args.max_steps, learning_rate=2e-5,
        warmup_ratio=0.03, lr_scheduler_type='linear', optim='adamw_torch',
        weight_decay=0.01, max_grad_norm=1, bf16=True, seed=20261108,
        eval_strategy='no' if smoke else 'epoch', save_strategy='no' if smoke else 'epoch',
        save_total_limit=2, load_best_model_at_end=not smoke,
        metric_for_best_model='macro_accuracy', greater_is_better=True,
        remove_unused_columns=False, label_names=['labels'], logging_steps=25, report_to='none',
    )
    if args.complete_comparison:
        previous = json.loads((output/'run.json').read_text(encoding='utf-8'))
        if (previous['smoke'] or previous['data'] != inventory or previous['dimension_prompts'] != prompts
                or previous['regression_run'] != str(args.regression_run.resolve())):
            raise ValueError('Saved pairwise results are from a different experiment')
        if (output/'comparison.json').exists():
            raise FileExistsError(output/'comparison.json')
        pairwise_metrics = json.loads((output/'pairwise.metrics.json').read_text(encoding='utf-8'))
        if any(pairwise_metrics[s]['pairs'] != len(pairs[s]) for s in ('dev', 'test')):
            raise ValueError('Saved pairwise results have unexpected split sizes')
    elif args.resume_from_checkpoint:
        previous = json.loads((output/'run.json').read_text(encoding='utf-8'))
        settings.logging_dir = previous['training_arguments']['logging_dir']
    run_config = {'data': inventory, 'regression_run': str(args.regression_run.resolve()),
                  'objective': 'Unweighted Bradley-Terry on per-dimension score-derived preferences',
                  'training_arguments': settings.to_dict(), 'smoke': smoke,
                  'source_code_hashes': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
                  'dimension_prompts': prompts, 'pair_batch_size': 8,
                  'note': 'Same base/LoRA/prompt; two epochs, not equal optimizer steps or total tokens'}
    run_config = json.loads(json.dumps(run_config))
    if not args.complete_comparison:
        if args.resume_from_checkpoint:
            if json.loads((output/'run.json').read_text(encoding='utf-8')) != run_config:
                raise ValueError('Resume configuration mismatch')
        else:
            write_json(output/'run.json', run_config)
        model = make_adapter(prepare_base(args.model_dir, tokenizer.pad_token_id, True, mode='lora'))
        model.config.problem_type = 'regression'
        trainer = PairTrainer(model=model, args=settings, train_dataset=train,
                              eval_dataset=encoded['dev'], data_collator=collate, processing_class=tokenizer,
                              callbacks=[SaveProgress()],
                              compute_metrics=lambda pred: ranking_metrics(
                                  np.asarray(pred.predictions).reshape(-1).tolist(), keys['dev'], pairs['dev']))
        trainer.model_accepts_loss_kwargs = False
        trained = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
        trainer.save_model(str(output/'adapter'))
        write_json(output/'training_metrics.json', {'train': trained.metrics, 'best_checkpoint': trainer.state.best_model_checkpoint})
    if smoke:
        trainer.compute_metrics = None
        reference = np.asarray(trainer.predict(encoded['dev'][:32]).predictions)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        model = PeftModel.from_pretrained(
            prepare_base(args.model_dir, tokenizer.pad_token_id, False, mode='lora'), output/'adapter')
        model.config.problem_type = 'regression'
        trainer = Trainer(model=model, args=settings, processing_class=tokenizer, data_collator=padding)
        restored = np.asarray(trainer.predict(encoded['dev'][:32]).predictions)
        np.testing.assert_allclose(restored, reference, atol=1e-3, rtol=0)
        write_json(output/'smoke_verified.json', {'reload_max_abs_error': float(np.max(np.abs(restored-reference))),
                                               'finite': bool(np.isfinite(restored).all()), 'steps': args.max_steps})
        return

    def evaluate_variant(name, evaluator):
        evaluator.compute_metrics = None
        predicted = {s: np.asarray(evaluator.predict(encoded[s]).predictions).reshape(-1).tolist() for s in ('dev','test')}
        if not all(np.isfinite(predicted[s]).all() for s in predicted):
            raise ValueError('Nonfinite predictions')
        calibration = calibrate(predicted['dev'], keys['dev'], rows['dev'])
        result = {'dev': ranking_metrics(predicted['dev'], keys['dev'], pairs['dev']),
                  'test': ranking_metrics(predicted['test'], keys['test'], pairs['test']),
                  'dev_fitted_calibration': calibration,
                  'calibrated_test': calibrated_mae(predicted['test'], keys['test'], rows['test'], calibration)}
        with (output/f'{name}.predictions.jsonl').open('w', encoding='utf-8') as f:
            for split, values in predicted.items():
                for (work, candidate, dim), value in zip(keys[split], values):
                    f.write(json.dumps({'split':split, 'work_id':work,'candidate_id':candidate,
                                        'dimension':dim,'reward':value})+'\n')
        write_json(output/f'{name}.metrics.json', result)
        return result

    if args.complete_comparison:
        results = {'pairwise': pairwise_metrics}
    else:
        results = {'pairwise': evaluate_variant('pairwise', trainer)}
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
    prediction_settings = TrainingArguments(
        output_dir=str(output/'checkpoints'), per_device_eval_batch_size=1, bf16=True,
        remove_unused_columns=False, label_names=['labels'], report_to='none',
    )
    for name in ('regression', 'base'):
        print(f'Evaluating {name} on dev and test', flush=True)
        model = prepare_base(args.model_dir, tokenizer.pad_token_id, False, mode='lora')
        model.config.problem_type = 'regression'
        if name == 'regression':
            model = PeftModel.from_pretrained(model, args.regression_run/'adapter')
        trainer = Trainer(model=model, args=prediction_settings, processing_class=tokenizer, data_collator=padding)
        results[name] = evaluate_variant(name, trainer)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
    write_json(output/'comparison.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=OUTPUT)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--regression-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--resume-from-checkpoint', type=Path)
    parser.add_argument('--complete-comparison', action='store_true',
                        help='Reuse saved full-run pairwise metrics and evaluate the two baselines only')
    args = parser.parse_args()
    if args.complete_comparison and (args.resume_from_checkpoint or args.max_steps > 0):
        parser.error('--complete-comparison cannot be combined with training options')
    run(args)


if __name__ == '__main__':
    main()
