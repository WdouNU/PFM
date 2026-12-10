"""Shared data, model, and training utilities for the QNLI experiments.

The only new mechanism is a deterministic, fixed-length weighted task stream
with an explicit per-task frequency multiplier. Unique train rows, validation
rows, total microbatches, optimizer steps, and all model/training settings stay
fixed across paired shared/residual arms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
import sys
import os
import numpy as np
import random
import argparse
import functools
import hashlib
import json
import time
import math
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from pathlib import Path

# Add paths for LoRA and shared-private LoRA
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(base_dir, 'LoRA-main'))
sys.path.insert(0, base_dir)

import loralib as lora
from loralib import mark_only_lora_as_trainable
from pfm.inject_shared_private_lora import inject_shared_private_lora, set_active_task
from pfm.gamma_schedule import GammaScheduler

from transformers import (
    AutoTokenizer,
    AutoConfig,
    LlamaTokenizer,
    LlamaForSequenceClassification,
    get_cosine_schedule_with_warmup,
)

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

def set_deterministic(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PerTaskHead(nn.Module):
    """Per-task classification heads to eliminate gradient interference in MTL.

    Each task gets its own nn.Linear(hidden_size, num_labels) so that
    gradient updates for one task never corrupt another task's decision boundary.
    """
    TASK_NUM_LABELS = {
        'cola': 2, 'sst2': 2, 'mrpc': 2, 'qqp': 2,
        'qnli': 2, 'rte': 2, 'mnli': 3, 'stsb': 1,
    }

    def __init__(self, hidden_size, tasks, initializer_range=0.02):
        super().__init__()
        self.heads = nn.ModuleDict({
            t: nn.Linear(hidden_size, self.TASK_NUM_LABELS.get(t, 2), bias=False)
            for t in tasks
        })
        for head in self.heads.values():
            nn.init.normal_(head.weight, mean=0.0, std=initializer_range)
        self.current_task = tasks[0]

    def set_task(self, task):
        if task in self.heads:
            self.current_task = task

    def forward(self, x):
        return self.heads[self.current_task](x)


TASK_LABEL_WORDS = {
    'cola': ['unacceptable', 'acceptable'],
    'sst2': ['negative', 'positive'],
    'mrpc': ['different', 'equivalent'],
    'qqp': ['different', 'equivalent'],
    'qnli': ['entailment', 'not'],
    'rte': ['not', 'entailment'],
    'mnli': ['entailment', 'neutral', 'contradiction'],
}


def _format_glue_example(task: str, item):
    """Paper-protocol approximation: add a short task template before classification."""
    if task == 'sst2':
        return f"Sentence: {item}\nQuestion: Is the sentiment positive or negative?\nAnswer:"
    if task == 'cola':
        return f"Sentence: {item}\nQuestion: Is this sentence grammatically acceptable?\nAnswer:"
    if task == 'mnli':
        premise, hypothesis = item
        return f"Premise: {premise}\nHypothesis: {hypothesis}\nQuestion: entailment, neutral, or contradiction?\nAnswer:"
    if task == 'stsb':
        s1, s2 = item
        return f"Sentence 1: {s1}\nSentence 2: {s2}\nQuestion: How semantically similar are these sentences?\nScore:"
    if task == 'qqp':
        q1, q2 = item
        return f"Question 1: {q1}\nQuestion 2: {q2}\nQuestion: Are these questions equivalent?\nAnswer:"
    if task == 'qnli':
        question, sentence = item
        return f"Question: {question}\nSentence: {sentence}\nQuestion: Does the sentence answer the question?\nAnswer:"
    if task == 'rte':
        premise, hypothesis = item
        return f"Premise: {premise}\nHypothesis: {hypothesis}\nQuestion: Does the premise entail the hypothesis?\nAnswer:"
    if task == 'mrpc':
        s1, s2 = item
        return f"Sentence 1: {s1}\nSentence 2: {s2}\nQuestion: Are these sentences equivalent?\nAnswer:"
    return str(item)


def apply_glue_templates(datasets: Dict[str, dict], tasks: List[str]):
    print("[Protocol] Applying GLUE task templates to train/validation text.")
    for task in tasks:
        datasets[task]['texts'] = [_format_glue_example(task, x) for x in datasets[task]['texts']]
        datasets[task]['val_texts'] = [_format_glue_example(task, x) for x in datasets[task]['val_texts']]


def init_label_word_heads(model, tokenizer, tasks: List[str]):
    """Initialize per-task head rows from base LM label-word embeddings."""
    if not hasattr(model, 'score') or not hasattr(model.score, 'heads'):
        print("[Protocol] label-word head init skipped: model.score is not PerTaskHead.")
        return
    emb = model.get_input_embeddings().weight.detach()
    initialized = []
    with torch.no_grad():
        for task in tasks:
            words = TASK_LABEL_WORDS.get(task)
            head = model.score.heads[task] if task in model.score.heads else None
            if not words or head is None or head.weight.shape[0] != len(words):
                continue
            rows = []
            for word in words:
                ids = tokenizer(" " + word, add_special_tokens=False).input_ids
                if not ids:
                    ids = tokenizer(word, add_special_tokens=False).input_ids
                rows.append(emb[ids].mean(dim=0))
            head.weight.copy_(torch.stack(rows).to(device=head.weight.device, dtype=head.weight.dtype))
            initialized.append(task)
    print(f"[Protocol] Label-word initialized heads: {initialized}")


def set_model_task(model, task):
    """Set active task on both shared-private LoRA modules and per-task classification head."""
    set_active_task(model, task)
    if hasattr(model, 'score') and hasattr(model.score, 'set_task'):
        model.score.set_task(task)


def compute_task_weights(datasets, tasks, weight_type='sqrt_inverse'):
    """Compute per-task loss weights to compensate for dataset size imbalance.

    sqrt_inverse: weight_t = sqrt(max_size / size_t)
    inverse:      weight_t = max_size / size_t
    """
    if weight_type == 'none':
        return None
    sizes = {t: len(datasets[t]['texts']) for t in tasks}
    max_size = max(sizes.values())
    if weight_type == 'sqrt_inverse':
        weights = {t: math.sqrt(max_size / s) for t, s in sizes.items()}
    elif weight_type == 'inverse':
        weights = {t: max_size / s for t, s in sizes.items()}
    else:
        return None
    print(f"[Task Weights] type={weight_type}")
    for t in tasks:
        print(f"  {t.upper()}: {weights[t]:.2f}x (n={sizes[t]})")
    return weights


def load_glue_data(tasks_to_load=None, max_retries: int = 3, retry_wait: float = 15.0):
    print("🔄 Loading GLUE datasets...")
    datasets = {}
    from datasets import load_dataset
    
    tasks = tasks_to_load or ['sst2', 'cola', 'mrpc', 'qqp', 'qnli', 'rte', 'mnli', 'stsb']
    for task in tasks:
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                d = load_dataset("glue", task)
                if task == 'sst2':
                    datasets[task] = {'texts': list(d['train']['sentence']), 'labels': list(d['train']['label']), 'num_labels': 2,
                                     'val_texts': list(d['validation']['sentence']), 'val_labels': list(d['validation']['label'])}
                elif task == 'cola':
                    datasets[task] = {'texts': list(d['train']['sentence']), 'labels': list(d['train']['label']), 'num_labels': 2,
                                     'val_texts': list(d['validation']['sentence']), 'val_labels': list(d['validation']['label'])}
                elif task == 'mnli':
                    datasets[task] = {'texts': list(zip(d['train']['premise'], d['train']['hypothesis'])), 'labels': list(d['train']['label']), 'num_labels': 3,
                                     'val_texts': list(zip(d['validation_matched']['premise'], d['validation_matched']['hypothesis'])), 'val_labels': list(d['validation_matched']['label'])}
                elif task == 'stsb':
                    datasets[task] = {'texts': list(zip(d['train']['sentence1'], d['train']['sentence2'])), 'labels': [float(x) for x in d['train']['label']], 'num_labels': 1,
                                     'val_texts': list(zip(d['validation']['sentence1'], d['validation']['sentence2'])), 'val_labels': [float(x) for x in d['validation']['label']]}
                elif task == 'qqp':
                    datasets[task] = {'texts': list(zip(d['train']['question1'], d['train']['question2'])), 'labels': list(d['train']['label']), 'num_labels': 2,
                                     'val_texts': list(zip(d['validation']['question1'], d['validation']['question2'])), 'val_labels': list(d['validation']['label'])}
                elif task == 'qnli':
                    datasets[task] = {'texts': list(zip(d['train']['question'], d['train']['sentence'])), 'labels': list(d['train']['label']), 'num_labels': 2,
                                     'val_texts': list(zip(d['validation']['question'], d['validation']['sentence'])), 'val_labels': list(d['validation']['label'])}
                else: # MRPC, RTE
                    datasets[task] = {'texts': list(zip(d['train']['sentence1'], d['train']['sentence2'])), 'labels': list(d['train']['label']), 'num_labels': 2,
                                     'val_texts': list(zip(d['validation']['sentence1'], d['validation']['sentence2'])), 'val_labels': list(d['validation']['label'])}
                print(f"  ✅ {task.upper()} loaded: {len(datasets[task]['texts'])} samples")
                break
            except Exception as e:
                last_err = e
                print(f"  ⚠️ {task.upper()} load attempt {attempt}/{max_retries} failed: {e}")
                if attempt < max_retries:
                    time.sleep(retry_wait)
        else:
            raise RuntimeError(f"Failed to load GLUE task {task} after {max_retries} attempts") from last_err
    return datasets

def tokenize_data(texts, labels, tokenizer, max_length: int = 128):
    if isinstance(texts[0], tuple):
        s1, s2 = zip(*texts)
        enc = tokenizer(list(s1), list(s2), truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    else:
        enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    
    lbl_dtype = torch.float32 if isinstance(labels[0], float) else torch.long
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.as_tensor(labels, dtype=lbl_dtype))

def evaluate_model(model, dataloader, device, task_name: str = ""):
    model.eval()
    if task_name: set_model_task(model, task_name)
    all_preds, all_labels = [], []
    
    # Task to num_labels mapping
    n_labels = 3 if task_name == 'mnli' else (1 if task_name == 'stsb' else 2)
    
    with torch.no_grad():
        for batch in dataloader:
            ids, mask, lbls = [x.to(device) for x in batch]
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            
            # Slice logits to match the specific task's number of labels
            logits = out.logits[:, :n_labels]
            
            if task_name == 'stsb':
                preds = logits.squeeze(-1).float().cpu().numpy()
            else:
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(lbls.cpu().numpy())
    
    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    if task_name == 'stsb':
        from scipy.stats import pearsonr, spearmanr
        p = pearsonr(all_preds, all_labels)[0]
        s = spearmanr(all_preds, all_labels)[0]
        return {'combined': (p + s) / 2, 'pearson': p, 'spearman': s}
    elif task_name == 'cola':
        return {'mcc': matthews_corrcoef(all_labels, all_preds), 'accuracy': accuracy_score(all_labels, all_preds)}
    else:
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='binary' if 'mnli' not in task_name else 'macro')
        return {'accuracy': acc, 'f1': f1}

def configure_shared_private_trainable_params(model, shared_private_modules, train_task=True, train_shared=True, train_mixing=True):
    """
    Configure trainable params for current CommonsenseSharedPrivateLoRALinear API.
    Old API `shared_private_lora_parameters` is removed, so we explicitly enable LoRA A/B matrices.
    """
    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    enabled_tensors = 0

    for m in shared_private_modules:
        if train_task and hasattr(m, "task_lora"):
            for task_layer in m.task_lora.values():
                for n, p in task_layer.named_parameters():
                    if n in ("lora_A", "lora_B"):
                        p.requires_grad = True
                        enabled_tensors += 1

        if train_shared and hasattr(m, "shared_lora"):
            for n, p in m.shared_lora.named_parameters():
                if n == "lora_A":
                    p.requires_grad = True
                    enabled_tensors += 1
                elif n == "lora_B" and not hasattr(m, "shared_B_experts"):
                    p.requires_grad = True
                    enabled_tensors += 1
            if hasattr(m, "shared_B_experts"):
                m.shared_B_experts.requires_grad = True
                enabled_tensors += 1
            if hasattr(m, "shared_B_logits"):
                m.shared_B_logits.requires_grad = True
                enabled_tensors += 1

        if train_mixing and getattr(m, "mixing", None) is not None:
            for p in m.mixing.parameters():
                p.requires_grad = True
                enabled_tensors += 1

    # Keep classification head trainable
    if hasattr(model, 'score'):
        for p in model.score.parameters():
            p.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / max(total_params, 1)
    fair_base_params = 6_607_093_760
    fair_trainable_pct = 100.0 * trainable_params / fair_base_params
    print(f"[shared-private LoRA] Enabled trainable tensors: {enabled_tensors}, trainable params: {trainable_params}")
    print(f"[shared-private LoRA] Total params: {total_params}, Trainable(%, internal denom): {trainable_pct:.4f}")
    print(f"[shared-private LoRA] Trainable(%, LLaMA2-7B fair denom): {fair_trainable_pct:.4f}")


def apply_task_residual_forward_mask(shared_private_modules, enabled_tasks):
    """Runtime-only mask for the task-private residual branch.

    This is intentionally separate from gamma.  Gamma is a trained checkpoint
    state/curriculum variable; this mask lets eval ablations remove only the
    B_task A_task residual path while leaving shared/mixing paths unchanged.
    """
    enabled_tasks = list(enabled_tasks or [])
    masked = 0
    for m in shared_private_modules:
        if hasattr(m, "set_task_residual_enabled_tasks"):
            m.set_task_residual_enabled_tasks(enabled_tasks)
            masked += 1
    print(
        f"[ResidualMask] task residual enabled_tasks={enabled_tasks} "
        f"on {masked}/{len(shared_private_modules)} shared-private LoRA modules"
    )


class MultiTaskDataLoader:
    def __init__(self, dataloaders: Dict[str, DataLoader], sampling_type: str = "balanced",
                 seed: Optional[int] = None, sampling_power: float = 1.0,
                 sampling_multipliers: Optional[Dict[str, float]] = None,
                 max_micro_steps: int = 0):
        self.dataloaders = dataloaders
        self.task_names = list(dataloaders.keys())
        self.sampling_type = sampling_type
        self.sampling_power = sampling_power
        self.seed = seed
        self.rng = random.Random(seed) if seed is not None else random
        self.sampling_multipliers = {
            name: float((sampling_multipliers or {}).get(name, 1.0))
            for name in self.task_names
        }
        for name, value in self.sampling_multipliers.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"sampling multiplier for {name} must be finite and >0, got {value}")
        
        if sampling_type == "proportional":
            self.total_steps = sum(len(dl) for dl in dataloaders.values())
        elif sampling_type == "weighted":
            # Compute-matched task resampling.  Keep the same total number of
            # micro-batches as proportional sampling, but draw task identities
            # with p(task) ∝ n_task^sampling_power.
            #
            # power=1.0 recovers proportional sampling in expectation.
            # power=0.0 gives uniform task probability without increasing the
            # epoch length like the older balanced sampler does.
            natural_total = sum(len(dl) for dl in dataloaders.values())
            self.total_steps = int(max_micro_steps) if int(max_micro_steps) > 0 else natural_total
            sizes = np.array([max(1, len(dataloaders[name])) for name in self.task_names], dtype=np.float64)
            weights = np.power(sizes, float(sampling_power))
            multipliers = np.array([self.sampling_multipliers[name] for name in self.task_names], dtype=np.float64)
            weights = weights * multipliers
            weights = weights / weights.sum()
            self.weighted_probs = weights.tolist()
            local_rng = random.Random(seed) if seed is not None else random.Random()
            self.weighted_indices = local_rng.choices(
                range(len(self.task_names)), weights=self.weighted_probs, k=self.total_steps
            )
            self.draw_counts = {
                name: int(sum(idx == i for idx in self.weighted_indices))
                for i, name in enumerate(self.task_names)
            }
            self.sequence_hash = hashlib.sha256(
                bytes(self.weighted_indices)
            ).hexdigest()
            print(
                f"[TaskSampling] weighted power={sampling_power} total_steps={self.total_steps} "
                f"natural_total={natural_total} sequence_hash={self.sequence_hash}"
            )
            for name, size, prob in zip(self.task_names, sizes.tolist(), self.weighted_probs):
                print(
                    f"  {name.upper()}: batches={int(size)} multiplier={self.sampling_multipliers[name]:.6g} "
                    f"prob={prob:.6f} expected_steps={prob * self.total_steps:.1f} "
                    f"realized_steps={self.draw_counts[name]}"
                )
        else: # balanced / uniform
            # We want to loop until the longest task is finished
            self.max_len = max(len(dl) for dl in dataloaders.values())
            self.total_steps = self.max_len * len(self.task_names)
            
    def __iter__(self):
        iters = {name: iter(dl) for name, dl in self.dataloaders.items()}
        
        if self.sampling_type == "proportional":
            indices = []
            for i, name in enumerate(self.task_names): indices.extend([i] * len(self.dataloaders[name]))
            self.rng.shuffle(indices)
            for idx in indices:
                name = self.task_names[idx]
                yield next(iters[name]), name
        elif self.sampling_type == "weighted":
            for idx in self.weighted_indices:
                name = self.task_names[idx]
                try:
                    batch = next(iters[name])
                except StopIteration:
                    iters[name] = iter(self.dataloaders[name])
                    batch = next(iters[name])
                yield batch, name
        else: # balanced sampling
            for _ in range(self.max_len):
                # Shuffle task order in each "meta-batch"
                task_order = list(self.task_names)
                self.rng.shuffle(task_order)
                for name in task_order:
                    try:
                        batch = next(iters[name])
                    except StopIteration:
                        # Re-initialize iterator if smaller task is finished
                        iters[name] = iter(self.dataloaders[name])
                        batch = next(iters[name])
                    yield batch, name
            
    def __len__(self): return self.total_steps

def get_task_max_length(task_name: str, single_max_length: int, pair_max_length: int) -> int:
    pair_tasks = {'mrpc', 'qqp', 'qnli', 'rte', 'mnli', 'stsb'}
    return pair_max_length if task_name in pair_tasks else single_max_length

def maybe_subsample(texts, labels, max_samples: int, rng: np.random.Generator):
    if max_samples <= 0 or len(texts) <= max_samples:
        return texts, labels
    idx = np.sort(rng.choice(len(texts), size=max_samples, replace=False))
    return [texts[i] for i in idx], [labels[i] for i in idx]

def stable_int_seed(base_seed: int, *parts, modulo: int = 2**63 - 1) -> int:
    """Derive deterministic independent seeds without relying on Python hash()."""
    payload = "::".join([str(base_seed), *map(str, parts)]).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % modulo

def seed_worker_with_base(worker_id: int, base_seed: int):
    worker_seed = stable_int_seed(base_seed, "worker", worker_id, modulo=2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)

def make_loader(dataset, batch_size: int, shuffle: bool, args,
                generator_seed: Optional[int] = None):
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": args.num_workers,
    }
    if shuffle and generator_seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(generator_seed))
        kwargs["generator"] = generator
        kwargs["worker_init_fn"] = functools.partial(
            seed_worker_with_base,
            base_seed=int(generator_seed),
        )
    if args.num_workers > 0:
        kwargs["pin_memory"] = args.pin_memory
        kwargs["persistent_workers"] = args.persistent_workers
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(dataset, **kwargs)

def apply_lora_to_llama(
    model,
    device,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
):
    target_modules = target_modules or ['q_proj', 'v_proj']
    count = 0
    # Use a list to avoid issues with modifying the model during iteration
    modules_to_replace = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(t in name for t in target_modules):
            if 'score' in name: continue
            modules_to_replace.append((name, module))
            
    for name, module in modules_to_replace:
        new_layer = lora.Linear(module.in_features, module.out_features, r=rank, lora_alpha=alpha, lora_dropout=dropout, bias=module.bias is not None)
        
        # Copy weights
        new_layer.weight.data = module.weight.data.detach().clone()
        if module.bias is not None:
            new_layer.bias.data = module.bias.data.detach().clone()
        
        # Replace in model
        parts = name.split('.')
        parent = model
        for part in parts[:-1]: parent = getattr(parent, part)
        setattr(parent, parts[-1], new_layer.to(device))
        
        # Explicitly delete old module weights to save VRAM
        module.weight.data = torch.empty(0)
        if module.bias is not None: module.bias.data = torch.empty(0)
        count += 1
        
    print(f"[LoRA] Converted {count} target modules to LoRA wrappers: {target_modules}")
    mark_only_lora_as_trainable(model)
    return model, count

GLUE_PRIMARY_METRIC = {
    'stsb': 'combined', 'cola': 'mcc',
    'mrpc': 'f1', 'qqp': 'f1',
}

def get_primary_metric(task: str, metrics: dict) -> float:
    key = GLUE_PRIMARY_METRIC.get(task, 'accuracy')
    return metrics[key]

def get_paper_metric_name(task: str) -> str:
    if task == 'cola':
        return 'mcc'
    if task == 'stsb':
        return 'pearson'
    return 'accuracy'

def get_paper_metric(task: str, metrics: dict) -> float:
    return metrics[get_paper_metric_name(task)]

def write_training_summary(output_dir: str, filename: str, summary: dict):
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, filename)
    with open(results_path, 'w') as f:
        json.dump(summary, f, indent=2)
    return results_path

def parse_task_value_map(spec: str, value_type):
    if not spec:
        return {}
    parsed = {}
    for raw_item in spec.split(','):
        item = raw_item.strip()
        if not item:
            continue
        if ':' not in item:
            raise ValueError(f"Expected task:value in map spec, got {item!r}")
        task, value = item.split(':', 1)
        parsed[task.strip().lower()] = value_type(value.strip())
    return parsed

def is_adapter_checkpoint_param(name: str) -> bool:
    """Parameters required to reproduce adapter behavior, even if frozen."""
    if "shared_lora.lora_B" in name:
        # The shared branch uses shared_B_experts instead of loralib's B.
        return False
    if name.startswith("score.") or ".score." in name:
        return True
    if "shared_B_experts" in name or "shared_B_logits" in name:
        return True
    if ".mixing." in name or ".mixing" in name:
        return True
    if "task_lora" in name and (name.endswith("lora_A") or name.endswith("lora_B")):
        return True
    if name.endswith("lora_A") or name.endswith("lora_B"):
        return True
    return False

def snapshot_trainable_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            state[name] = param.detach().cpu().clone()
    return state

def snapshot_adapter_state_all(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Snapshot all adapter/head tensors, not just currently trainable tensors.

    During refinement the shared branch is frozen, so a requires_grad-only
    snapshot silently drops shared_lora/shared_B/mixing tensors. That creates
    incomplete checkpoints that cannot reproduce the post-refine model.
    """
    state = {}
    for name, param in model.named_parameters():
        if is_adapter_checkpoint_param(name):
            state[name] = param.detach().cpu().clone()
    return state

def checkpoint_integrity_report(model: nn.Module, state: Dict[str, torch.Tensor]) -> Dict[str, object]:
    expected = {
        name: tuple(param.shape)
        for name, param in model.named_parameters()
        if is_adapter_checkpoint_param(name)
    }
    state_shapes = {
        name: tuple(tensor.shape)
        for name, tensor in state.items()
        if torch.is_tensor(tensor)
    }
    missing = sorted([name for name in expected if name not in state_shapes])
    unexpected = sorted([name for name in state_shapes if name not in expected])
    shape_mismatch = sorted([
        {
            'name': name,
            'expected': list(expected[name]),
            'found': list(state_shapes[name]),
        }
        for name in expected
        if name in state_shapes and expected[name] != state_shapes[name]
    ], key=lambda x: x['name'])
    return {
        'expected_tensors': len(expected),
        'checkpoint_tensors': len(state_shapes),
        'missing_count': len(missing),
        'unexpected_count': len(unexpected),
        'shape_mismatch_count': len(shape_mismatch),
        'missing': missing[:50],
        'unexpected': unexpected[:50],
        'shape_mismatch': shape_mismatch[:50],
        'ok': len(missing) == 0 and len(shape_mismatch) == 0,
    }

def write_checkpoint_integrity(output_dir: str, filename: str, report: Dict[str, object]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)
    return path

def restore_trainable_state(model: nn.Module, state: Dict[str, torch.Tensor]):
    name_to_param = dict(model.named_parameters())
    restored = 0
    missing = []
    for name, tensor in state.items():
        param = name_to_param.get(name)
        if param is None:
            missing.append(name)
            continue
        with torch.no_grad():
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
        restored += 1
    print(f"[Checkpoint] Restored {restored} trainable tensors from best joint state")
    if missing:
        print(f"[Checkpoint] Missing tensors during restore: {len(missing)}")


def build_optimizer(model: nn.Module, lr: float, lora_plus_ratio: float = 1.0):
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if lora_plus_ratio <= 1.0:
        return AdamW([p for _, p in params], lr=lr)

    a_params, b_params, other_params = [], [], []
    for name, param in params:
        if name.endswith("lora_A"):
            a_params.append(param)
        elif name.endswith("lora_B") or "shared_B_experts" in name:
            b_params.append(param)
        else:
            other_params.append(param)

    groups = []
    if a_params:
        groups.append({"params": a_params, "lr": lr})
    if b_params:
        groups.append({"params": b_params, "lr": lr * lora_plus_ratio})
    if other_params:
        groups.append({"params": other_params, "lr": lr})
    print(
        f"[LoRA+] enabled: A/other lr={lr:.2e}, B/expert lr={lr * lora_plus_ratio:.2e}, "
        f"ratio={lora_plus_ratio:g}, groups={{A:{len(a_params)}, B:{len(b_params)}, other:{len(other_params)}}}"
    )
    return AdamW(groups)


def load_trainable_checkpoint(model: nn.Module, checkpoint_path: str):
    if not checkpoint_path:
        return
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Trainable checkpoint not found: {checkpoint_path}")
    print(f"[Checkpoint] Loading trainable state from {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu")
    report = checkpoint_integrity_report(model, state)
    print(
        "[Checkpoint] Integrity: "
        f"expected={report['expected_tensors']}, ckpt={report['checkpoint_tensors']}, "
        f"missing={report['missing_count']}, shape_mismatch={report['shape_mismatch_count']}, "
        f"unexpected={report['unexpected_count']}"
    )
    if not report['ok']:
        raise RuntimeError(
            "Checkpoint integrity failed. This checkpoint is incomplete or incompatible; "
            f"missing={report['missing'][:8]}, shape_mismatch={report['shape_mismatch'][:3]}"
        )
    restore_trainable_state(model, state)

def save_best_trainable_checkpoint(
    model: nn.Module,
    output_dir: str,
    epoch: int,
    paper_avg: float,
    avg: float,
    optim_step: int,
) -> Dict[str, torch.Tensor]:
    """Snapshot and immediately persist the best paper-metric adapter state."""
    state = snapshot_adapter_state_all(model)
    os.makedirs(output_dir, exist_ok=True)
    best_state_path = os.path.join(output_dir, 'best_joint_trainable.pt')
    torch.save(state, best_state_path)
    integrity = checkpoint_integrity_report(model, state)
    integrity_path = write_checkpoint_integrity(output_dir, 'best_joint_trainable_integrity.json', integrity)
    meta_path = os.path.join(output_dir, 'best_joint_trainable_meta.json')
    with open(meta_path, 'w') as f:
        json.dump({
            'selection_metric': 'paper_average',
            'state_type': 'full_adapter_state_all',
            'epoch': epoch,
            'paper_average': paper_avg,
            'average': avg,
            'optim_step': optim_step,
            'checkpoint': best_state_path,
            'integrity': integrity_path,
        }, f, indent=2)
    print(
        f"  Best joint trainable state saved to {best_state_path} "
        f"(paper_avg={paper_avg:.4f} @ E{epoch}, integrity_ok={integrity['ok']})"
    )
    return state

def save_full_adapter_checkpoint(model: nn.Module, output_dir: str, filename: str, meta: Dict[str, object]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    state = snapshot_adapter_state_all(model)
    ckpt_path = os.path.join(output_dir, filename)
    torch.save(state, ckpt_path)
    integrity = checkpoint_integrity_report(model, state)
    stem = os.path.splitext(filename)[0]
    integrity_path = write_checkpoint_integrity(output_dir, f'{stem}_integrity.json', integrity)
    meta_path = os.path.join(output_dir, f'{stem}_meta.json')
    with open(meta_path, 'w') as f:
        json.dump({
            **meta,
            'state_type': 'full_adapter_state_all',
            'checkpoint': ckpt_path,
            'integrity': integrity_path,
            'integrity_ok': integrity['ok'],
        }, f, indent=2)
    print(f"[Checkpoint] Full adapter checkpoint saved to {ckpt_path} (integrity_ok={integrity['ok']})")
    if not integrity['ok']:
        raise RuntimeError(f"Saved checkpoint failed integrity check: {integrity}")
    return ckpt_path

def select_refinement_tasks(datasets: Dict[str, dict], tasks: List[str], small_tasks_only: bool, threshold: int) -> List[str]:
    if not small_tasks_only:
        return list(tasks)
    selected = [t for t in tasks if len(datasets[t]['texts']) <= threshold]
    print(f"[Refine] small_tasks_only=True, threshold={threshold}, tasks={selected}")
    return selected

def train_model(model, train_loader, val_loaders, device, task_name, lr, epochs,
                gamma_scheduler, ortho_lambda, grad_accum, shared_private_modules,
                output_dir=None, task_weights=None, track_best_trainable: bool = False,
                lora_plus_ratio: float = 1.0, residual_retractor=None):
    optimizer = build_optimizer(model, lr, lora_plus_ratio=lora_plus_ratio)
    total_optimizer_steps = (len(train_loader) * epochs + grad_accum - 1) // grad_accum
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_optimizer_steps * 0.06), total_optimizer_steps)
    
    is_joint = isinstance(train_loader, MultiTaskDataLoader)
    step = 0
    accum = 0
    best_avg = 0.0
    best_epoch = 0
    best_paper_avg = 0.0
    best_paper_epoch = 0
    best_trainable_state = None
    all_epoch_results = []
    nan_count = 0
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        epoch_loss = 0.0
        epoch_batches = 0
        for data in train_loader:
            batch, task = data if is_joint else (data, task_name)
            ids, mask, lbls = [x.to(device) for x in batch]
            
            set_model_task(model, task)
            if gamma_scheduler: current_gamma = gamma_scheduler.step(step)
            
            outputs = model(input_ids=ids, attention_mask=mask, use_cache=False)
            n_labels = 3 if task == 'mnli' else (1 if task == 'stsb' else 2)
            logits = outputs.logits[:, :n_labels]
            
            if task == 'stsb':
                task_loss = nn.MSELoss()(logits.view(-1).float(), lbls.view(-1).float())
            else:
                task_loss = nn.CrossEntropyLoss()(logits.view(-1, n_labels).float(), lbls.view(-1))
            
            if torch.isnan(task_loss):
                nan_count += 1
                if nan_count <= 5:
                    logits_info = f"logits_nan={torch.isnan(logits).any().item()}, logits_inf={torch.isinf(logits).any().item()}"
                    print(f"[NaN WARNING] step={step} task={task} {logits_info} lbl_range=[{lbls.min()},{lbls.max()}]", flush=True)
                accum += 1
                epoch_batches += 1
                continue

            tw = task_weights.get(task, 1.0) if task_weights else 1.0
            loss = tw * task_loss / grad_accum
            
            if ortho_lambda > 0:
                p = 0
                for m in shared_private_modules:
                    p += m.ortho_penalty()
                if len(shared_private_modules) > 0: loss += (ortho_lambda * (p / len(shared_private_modules))) / grad_accum
            
            loss.backward()
            epoch_loss += task_loss.item()
            epoch_batches += 1
            accum += 1
            if accum % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if residual_retractor is not None:
                    residual_retractor.retract_all()
                scheduler.step(); optimizer.zero_grad()
                step += 1
                if step == 1 or step % 50 == 0:
                    print(f"Step {step}: Loss {task_loss.item():.4f}, Task {task}, γ {current_gamma if gamma_scheduler else 0:.3f}", flush=True)

        avg_loss = epoch_loss / max(epoch_batches, 1)
        print(f"\n--- Epoch {epoch+1}/{epochs} (avg_loss={avg_loss:.4f}, optim_step={step}) ---")
        scores = []
        paper_scores_by_task = {}
        epoch_result = {'epoch': epoch + 1, 'loss': avg_loss, 'optim_step': step}
        v_dict = val_loaders if is_joint else {task_name: val_loaders}
        for t, loader in v_dict.items():
            m = evaluate_model(model, loader, device, t)
            s = get_primary_metric(t, m)
            primary_name = GLUE_PRIMARY_METRIC.get(t, 'accuracy')
            paper_name = get_paper_metric_name(t)
            paper_s = get_paper_metric(t, m)
            paper_scores_by_task[t] = paper_s
            if paper_name == primary_name:
                print(f"  {t.upper()}: {s:.4f} ({primary_name})")
            else:
                print(f"  {t.upper()}: {s:.4f} ({primary_name}) | paper={paper_s:.4f} ({paper_name})")
            epoch_result[t] = m
            scores.append(s)
        avg = float(np.mean(scores))
        epoch_result['average'] = avg
        paper_scores = [paper_scores_by_task[t] for t in v_dict]
        epoch_result['paper_scores'] = paper_scores_by_task
        paper_avg = float(np.mean(paper_scores))
        epoch_result['paper_average'] = paper_avg
        all_epoch_results.append(epoch_result)

        if avg > best_avg:
            best_avg = avg
            best_epoch = epoch + 1
        if paper_avg > best_paper_avg:
            best_paper_avg = paper_avg
            best_paper_epoch = epoch + 1
            if track_best_trainable:
                best_trainable_state = snapshot_adapter_state_all(model)
                if output_dir:
                    best_trainable_state = save_best_trainable_checkpoint(
                        model=model,
                        output_dir=output_dir,
                        epoch=best_paper_epoch,
                        paper_avg=best_paper_avg,
                        avg=avg,
                        optim_step=step,
                    )
        if is_joint:
            print(f"  >>> Average: {avg:.4f}  |  Best: {best_avg:.4f} @ E{best_epoch}")
            print(f"  >>> Paper Avg: {paper_avg:.4f}  |  Best: {best_paper_avg:.4f} @ E{best_paper_epoch}")
        if output_dir:
            partial_summary = {
                'best_avg': best_avg, 'best_epoch': best_epoch,
                'best_paper_avg': best_paper_avg, 'best_paper_epoch': best_paper_epoch,
                'total_optim_steps': step, 'epochs': all_epoch_results
            }
            partial_path = write_training_summary(output_dir, 'results_partial.json', partial_summary)
            print(f"  Partial results saved to {partial_path}")

    if output_dir:
        summary = {
            'best_avg': best_avg, 'best_epoch': best_epoch,
            'best_paper_avg': best_paper_avg, 'best_paper_epoch': best_paper_epoch,
            'total_optim_steps': step, 'epochs': all_epoch_results
        }
        results_path = write_training_summary(output_dir, 'results.json', summary)
        print(f"  Results saved to {results_path}")
        best_state_path = os.path.join(output_dir, 'best_joint_trainable.pt')
        if track_best_trainable and best_trainable_state is not None and not os.path.exists(best_state_path):
            best_state_path = os.path.join(output_dir, 'best_joint_trainable.pt')
            torch.save(best_trainable_state, best_state_path)
            print(f"  Best joint trainable state saved to {best_state_path}")
    
    return best_avg, best_epoch, best_paper_avg, best_paper_epoch, best_trainable_state

def run_experiment(args, device, datasets, tokenizer):
    missing_tasks = [t for t in args.tasks if t not in datasets]
    if missing_tasks:
        raise RuntimeError(f"Missing requested tasks after data loading: {missing_tasks}")
    data_seed = args.data_seed if args.data_seed is not None else args.seed
    print(f"[DataSeed] model_seed={args.seed}, data_seed={data_seed}")
    # Deliberately exclude topology from this seed: shared/residual paired arms
    # at the same frequency must consume the exact same task sequence.
    joint_loader_seed = stable_int_seed(
        data_seed, "qnli_controlled_imbalance", args.joint_sampling,
        ",".join(args.tasks), args.task_sampling_multipliers,
        args.max_micro_steps_per_epoch,
    )
    train_loader_seeds = {
        t: stable_int_seed(data_seed, "train_loader", t)
        for t in args.tasks
    }
    refine_loader_seeds = {
        t: stable_int_seed(data_seed, "refine_loader", t)
        for t in args.tasks
    }
    print(f"[DataSeed] joint_loader_seed={joint_loader_seed}")
    print("[DataSeed] per_task_train_loader_seeds=" + json.dumps(train_loader_seeds, sort_keys=True))
    rng = np.random.default_rng(data_seed)

    # Optional per-task subsampling for faster hyperparameter screening.
    work_datasets = {}
    for t in args.tasks:
        task_data = datasets[t]
        tr_texts, tr_labels = maybe_subsample(task_data['texts'], task_data['labels'], args.max_train_samples_per_task, rng)
        va_texts, va_labels = maybe_subsample(task_data['val_texts'], task_data['val_labels'], args.max_val_samples_per_task, rng)
        work_datasets[t] = {
            'texts': tr_texts,
            'labels': tr_labels,
            'val_texts': va_texts,
            'val_labels': va_labels,
            'num_labels': task_data['num_labels'],
        }
        if len(tr_texts) != len(task_data['texts']) or len(va_texts) != len(task_data['val_texts']):
            print(
                f"  ⚡ {t.upper()} subsampled: "
                f"train {len(task_data['texts'])}->{len(tr_texts)}, "
                f"val {len(task_data['val_texts'])}->{len(va_texts)}"
            )

    if args.use_glue_templates:
        apply_glue_templates(work_datasets, args.tasks)

    config = AutoConfig.from_pretrained(args.model, num_labels=3 if 'mnli' in args.tasks else 2)
    config.pad_token_id = tokenizer.pad_token_id
    load_kwargs = {"config": config, "torch_dtype": torch.bfloat16}
    if args.attn_implementation != "none":
        load_kwargs["attn_implementation"] = args.attn_implementation
    try:
        model = LlamaForSequenceClassification.from_pretrained(args.model, **load_kwargs).to(device)
    except TypeError:
        if "attn_implementation" in load_kwargs:
            print(f"⚠️ attn_implementation={args.attn_implementation} unsupported; fallback to default attention.")
            load_kwargs.pop("attn_implementation")
            model = LlamaForSequenceClassification.from_pretrained(args.model, **load_kwargs).to(device)
        else:
            raise
    model.config.pad_token_id = tokenizer.pad_token_id
    
    model, _ = apply_lora_to_llama(
        model,
        device,
        rank=args.lora_r,
        target_modules=args.target_modules,
    )
    
    shared_private_modules = []
    if args.method == 'shared_private_lora':
        task_alpha = float(args.lora_r) if args.balanced_scaling else None
        if task_alpha is not None:
            print(f"balanced_scaling enabled: task_alpha={task_alpha:g}, task_scale≈{task_alpha / max(1, args.lora_r):.2f}")
        model, shared_private_modules = inject_shared_private_lora(
            model,
            device,
            0.0,
            args.shared_r,
            tasks=args.tasks,
            enable_mixing=args.enable_mixing,
            r_task=args.lora_r,
            alpha_task=task_alpha,
            bmix_experts=args.shared_b_experts,
            bmix_temperature=args.bmix_temperature,
            target_modules=args.target_modules,
        )
        if not args.shared_head:
            init_range = getattr(model.config, 'initializer_range', 0.02)
            model.score = PerTaskHead(model.config.hidden_size, args.tasks, init_range).to(device).to(torch.bfloat16)
            print(f"[PerTaskHead] Created {len(args.tasks)} separate classification heads (init_std={init_range})")
            if args.label_word_head_init:
                init_label_word_heads(model, tokenizer, args.tasks)
        configure_shared_private_trainable_params(
            model=model,
            shared_private_modules=shared_private_modules,
            train_task=not args.freeze_task_joint,
            train_shared=not args.freeze_shared_joint,
            train_mixing=args.enable_mixing and not args.freeze_shared_joint,
        )
        load_trainable_checkpoint(model, args.load_trainable_checkpoint)
        if args.skip_joint_train and not args.load_trainable_checkpoint:
            raise ValueError("--skip_joint_train requires --load_trainable_checkpoint")
    
    residual_retractor = None
    if args.residual_constraint != 'none':
        if not args.freeze_shared_joint:
            raise ValueError("--residual_constraint requires --freeze_shared_joint")
        if args.freeze_task_joint:
            raise ValueError("--residual_constraint cannot be combined with --freeze_task_joint")
        from pfm.residual_constraints import NormalResidualRetractor
        residual_retractor = NormalResidualRetractor(
            shared_private_modules, mode=args.residual_constraint, seed=args.constraint_seed
        )
        residual_retractor.retract_all()
        rows = residual_retractor.audit_rows()
        if not rows or not all(row['audit_pass'] for row in rows):
            raise RuntimeError("initial normal residual retraction audit failed")
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            with open(os.path.join(args.output_dir, 'normal_constraint_initial_audit.json'), 'w') as f:
                json.dump(rows, f, indent=2)

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        trainable_named = [
            (name, int(param.numel()))
            for name, param in model.named_parameters() if param.requires_grad
        ]
        with open(os.path.join(args.output_dir, 'training.json'), 'w') as f:
            json.dump({
                'seed': args.seed,
                'data_seed': data_seed,
                'tasks': args.tasks,
                'freeze_shared_joint': args.freeze_shared_joint,
                'freeze_task_joint': args.freeze_task_joint,
                'residual_constraint': args.residual_constraint,
                'trainable_params': sum(count for _, count in trainable_named),
                'trainable_tensor_count': len(trainable_named),
                'trainable_names_hash': hashlib.sha256(
                    '\n'.join(name for name, _ in trainable_named).encode('utf-8')
                ).hexdigest(),
            }, f, indent=2)

    gamma_sch = None
    if args.method == 'shared_private_lora' and args.gamma_final > 0:
        total_train_samples = sum(len(work_datasets[t]['texts']) for t in args.tasks) if args.joint else len(work_datasets[args.tasks[0]]['texts'])
        natural_micro_batches = max(1, total_train_samples // args.batch_size)
        micro_batches_per_epoch = (
            args.max_micro_steps_per_epoch
            if args.joint and args.max_micro_steps_per_epoch > 0
            else natural_micro_batches
        )
        total_optimizer_steps = max(1, (micro_batches_per_epoch * args.epochs) // max(1, args.gradient_accumulation_steps))
        warmup = int(total_optimizer_steps * args.gamma_warmup_ratio)
        if args.gamma_warmup_ratio > 0 and warmup == 0:
            warmup = 1
        gamma_sch = GammaScheduler(shared_private_modules, args.gamma_final, warmup,
                                   schedule_type=getattr(args, 'gamma_schedule', 'linear'))

    if args.joint:
        train_loaders = {
            t: make_loader(
                tokenize_data(
                    work_datasets[t]['texts'],
                    work_datasets[t]['labels'],
                    tokenizer,
                    get_task_max_length(t, args.single_max_length, args.pair_max_length),
                ),
                batch_size=args.batch_size,
                shuffle=True,
                args=args,
                generator_seed=train_loader_seeds[t],
            )
            for t in args.tasks
        }
        val_loaders = {
            t: make_loader(
                tokenize_data(
                    work_datasets[t]['val_texts'],
                    work_datasets[t]['val_labels'],
                    tokenizer,
                    get_task_max_length(t, args.single_max_length, args.pair_max_length),
                ),
                batch_size=args.eval_batch_size,
                shuffle=False,
                args=args,
            )
            for t in args.tasks
        }
        train_loader = MultiTaskDataLoader(
            train_loaders,
            sampling_type=args.joint_sampling,
            seed=joint_loader_seed,
            sampling_power=args.task_sampling_power,
            sampling_multipliers=parse_task_value_map(
                args.task_sampling_multipliers, float
            ),
            max_micro_steps=args.max_micro_steps_per_epoch,
        )
        print(f"📦 Joint sampling={args.joint_sampling}, task_sampling_power={args.task_sampling_power}, steps/epoch={len(train_loader)}")
        tw = compute_task_weights(work_datasets, args.tasks, args.task_weight_type)
        if args.output_dir:
            draw_manifest = {
                'tasks': args.tasks,
                'sampling_type': args.joint_sampling,
                'sampling_power': args.task_sampling_power,
                'sampling_multipliers': parse_task_value_map(args.task_sampling_multipliers, float),
                'total_microbatches': len(train_loader),
                'expected_optimizer_steps': math.ceil(len(train_loader) * args.epochs / args.gradient_accumulation_steps),
                'joint_loader_seed': joint_loader_seed,
                'sequence_hash': getattr(train_loader, 'sequence_hash', None),
                'draw_counts': getattr(train_loader, 'draw_counts', None),
                'unique_train_rows': {t: len(work_datasets[t]['texts']) for t in args.tasks},
            }
            with open(os.path.join(args.output_dir, 'task_draw_manifest.json'), 'w') as f:
                json.dump(draw_manifest, f, indent=2, sort_keys=True)
            with open(os.path.join(args.output_dir, 'implementation_audit.csv'), 'w') as f:
                f.write('check,pass,observed,expected\n')
                f.write(f"fixed_microbatches,{len(train_loader) == args.max_micro_steps_per_epoch},{len(train_loader)},{args.max_micro_steps_per_epoch}\n")
                f.write(f"all_unique_rows_preserved,{args.max_train_samples_per_task == 0},{args.max_train_samples_per_task},0\n")
                f.write(f"fixed_validation_policy,{args.max_val_samples_per_task == 2048},{args.max_val_samples_per_task},2048\n")
                f.write(f"templates_disabled,{not args.use_glue_templates},{args.use_glue_templates},False\n")
                f.write(f"sequence_hash_present,{bool(getattr(train_loader, 'sequence_hash', None))},{getattr(train_loader, 'sequence_hash', None)},nonempty\n")
            with open(os.path.join(args.output_dir, 'consumed_feature_manifest.csv'), 'w') as f:
                f.write('feature_or_tensor,role,stage,consumed_by_final_model,required_by_contract\n')
                f.write('input_ids,new_representation,inference,true,true\n')
                f.write('attention_mask,mask_support,inference,true,true\n')
                f.write('task_id,control,inference,true,true\n')
                f.write('task_frequency_multiplier,control,train_only,false,true\n')
        if args.skip_joint_train:
            print("[Joint] Skipping joint training; using loaded trainable checkpoint as the refinement start.")
            if args.method == 'shared_private_lora':
                for m in shared_private_modules:
                    if hasattr(m, "set_gamma"):
                        m.set_gamma(args.gamma_final)
                print(f"[Joint] Set gamma={args.gamma_final:.3f} on {len(shared_private_modules)} shared-private LoRA modules for checkpoint eval/refine.")
                if args.disable_task_residual_forward:
                    apply_task_residual_forward_mask(shared_private_modules, [])
            best_avg = best_paper_avg = 0.0
            best_epoch = best_paper_epoch = 0
            best_trainable_state = None
            print("\n📊 Loaded-Checkpoint Joint Evaluation:")
            model.eval()
            ckpt_scores = []
            ckpt_paper_scores = []
            ckpt_metrics = {}
            for t, vl in val_loaders.items():
                m = evaluate_model(model, vl, device, t)
                s = get_primary_metric(t, m)
                paper_s = get_paper_metric(t, m)
                primary_name = GLUE_PRIMARY_METRIC.get(t, 'accuracy')
                print(f"  {t.upper()}: {s:.4f} ({primary_name}) | paper={paper_s:.4f}")
                ckpt_scores.append(s)
                ckpt_paper_scores.append(paper_s)
                ckpt_metrics[t] = m
            ckpt_avg = float(np.mean(ckpt_scores))
            ckpt_paper_avg = float(np.mean(ckpt_paper_scores))
            print(f"  >>> Loaded-Checkpoint Average: {ckpt_avg:.4f}")
            print(f"  >>> Loaded-Checkpoint Paper Avg: {ckpt_paper_avg:.4f}")
            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                with open(os.path.join(args.output_dir, 'loaded_checkpoint_results.json'), 'w') as f:
                    json.dump({
                        'loaded_checkpoint_avg': ckpt_avg,
                        'loaded_checkpoint_paper_avg': ckpt_paper_avg,
                        'scores': dict(zip(args.tasks, ckpt_scores)),
                        'paper_scores': dict(zip(args.tasks, ckpt_paper_scores)),
                        'metrics': ckpt_metrics,
                        'gamma_final': args.gamma_final,
                        'disable_task_residual_forward': args.disable_task_residual_forward,
                    }, f, indent=2)
        else:
            best_avg, best_epoch, best_paper_avg, best_paper_epoch, best_trainable_state = train_model(
                model, train_loader, val_loaders, device, "joint", args.lr, args.epochs,
                gamma_sch, args.ortho_lambda, args.gradient_accumulation_steps, shared_private_modules,
                output_dir=args.output_dir, task_weights=tw, track_best_trainable=True,
                lora_plus_ratio=args.lora_plus_ratio if args.lora_plus else 1.0,
                residual_retractor=residual_retractor,
            )
            if residual_retractor is not None and args.output_dir:
                rows = residual_retractor.audit_rows()
                with open(os.path.join(args.output_dir, 'normal_constraint_final_audit.json'), 'w') as f:
                    json.dump(rows, f, indent=2)
                if not all(row['audit_pass'] for row in rows):
                    raise RuntimeError("final normal residual retraction audit failed")
        
        # STAGE 2: REFINEMENT
        if args.refine_epochs > 0:
            if args.refine_from_best_joint and best_trainable_state is not None:
                restore_trainable_state(model, best_trainable_state)
                print(
                    f"[Refine] Restored best joint state from "
                    f"E{best_paper_epoch} selected by paper_avg={best_paper_avg:.4f} "
                    f"(best primary avg={best_avg:.4f} @ E{best_epoch})"
                )
            print("\n🚀 Starting Stage 2: Task-Specific Refinement (Shared Frozen)")
            for m in shared_private_modules:
                if hasattr(m, 'shared_lora'):
                    for n, p in m.shared_lora.named_parameters():
                        if n in ('lora_A', 'lora_B'):
                            p.requires_grad = False
                if hasattr(m, 'shared_B_experts'):
                    m.shared_B_experts.requires_grad = False
                if hasattr(m, 'shared_B_logits'):
                    m.shared_B_logits.requires_grad = False

            refine_tasks = select_refinement_tasks(
                work_datasets,
                args.tasks,
                args.refine_small_tasks_only,
                args.refine_small_task_threshold,
            )
            if not refine_tasks:
                print("  No tasks selected for refinement; skipping Stage 2.")

            refine_task_lr_scales = parse_task_value_map(args.refine_task_lr_scales, float)
            refine_task_epochs = parse_task_value_map(args.refine_task_epochs, int)

            for t in refine_tasks:
                task_refine_epochs = refine_task_epochs.get(t, args.refine_epochs)
                if task_refine_epochs <= 0:
                    print(f"  Skipping {t.upper()} refinement (task epochs={task_refine_epochs})")
                    continue
                task_lr_scale = refine_task_lr_scales.get(t, args.refine_lr_scale)
                refine_lr = args.lr * task_lr_scale
                if len(work_datasets[t]['texts']) <= args.refine_small_task_threshold:
                    refine_lr *= args.refine_small_task_lr_boost
                print(f"  Refining {t.upper()}... (lr={refine_lr:.2e}, epochs={task_refine_epochs}, lr_scale={task_lr_scale:g})")
                td = tokenize_data(work_datasets[t]['texts'], work_datasets[t]['labels'], tokenizer, get_task_max_length(t, args.single_max_length, args.pair_max_length))
                vd = tokenize_data(work_datasets[t]['val_texts'], work_datasets[t]['val_labels'], tokenizer, get_task_max_length(t, args.single_max_length, args.pair_max_length))
                refine_dir = os.path.join(args.output_dir, f"refine_{t}") if args.output_dir else None
                _, task_best_epoch, task_best_paper, task_best_paper_epoch, task_best_state = train_model(
                    model,
                    make_loader(
                        td,
                        batch_size=args.batch_size,
                        shuffle=True,
                        args=args,
                        generator_seed=refine_loader_seeds[t],
                    ),
                    make_loader(vd, batch_size=args.eval_batch_size, shuffle=False, args=args),
                    device, t, refine_lr, task_refine_epochs, None, 0.0,
                    args.gradient_accumulation_steps, shared_private_modules, output_dir=refine_dir,
                    track_best_trainable=True,
                    lora_plus_ratio=args.lora_plus_ratio if args.lora_plus_refine else 1.0,
                )
                if task_best_state is not None:
                    restore_trainable_state(model, task_best_state)
                    print(
                        f"  [Refine] Restored {t.upper()} best state "
                        f"(paper={task_best_paper:.4f} @ E{task_best_paper_epoch}, primary @ E{task_best_epoch})"
                    )
            
            print("\n📊 Post-Refinement Joint Evaluation:")
            model.eval()
            ref_scores = []
            ref_paper_scores = []
            ref_metrics = {}
            for t, vl in val_loaders.items():
                m = evaluate_model(model, vl, device, t)
                s = get_primary_metric(t, m)
                paper_s = get_paper_metric(t, m)
                primary_name = GLUE_PRIMARY_METRIC.get(t, 'accuracy')
                print(f"  {t.upper()}: {s:.4f} ({primary_name})")
                ref_scores.append(s)
                ref_paper_scores.append(paper_s)
                ref_metrics[t] = m
            ref_avg = float(np.mean(ref_scores))
            ref_paper_avg = float(np.mean(ref_paper_scores))
            print(f"  >>> Post-Refinement Average: {ref_avg:.4f}")
            print(f"  >>> Post-Refinement Paper Avg: {ref_paper_avg:.4f}")
            if args.output_dir:
                full_ckpt_path = save_full_adapter_checkpoint(
                    model,
                    args.output_dir,
                    'post_refinement_full_trainable.pt',
                    {
                        'selection_metric': 'post_refinement_paper_average',
                        'post_refinement_avg': ref_avg,
                        'post_refinement_paper_avg': ref_paper_avg,
                        'refine_epochs': args.refine_epochs,
                        'refine_lr_scale': args.refine_lr_scale,
                        'refine_small_tasks_only': args.refine_small_tasks_only,
                    },
                )
                ref_summary = {
                    'post_refinement_avg': ref_avg,
                    'post_refinement_paper_avg': ref_paper_avg,
                    'post_refinement_full_checkpoint': full_ckpt_path,
                    'scores': dict(zip(args.tasks, ref_scores)),
                    'paper_scores': dict(zip(args.tasks, ref_paper_scores)),
                    'metrics': ref_metrics,
                }
                with open(os.path.join(args.output_dir, 'post_refinement_results.json'), 'w') as f:
                    json.dump(ref_summary, f, indent=2)
    else:
        for t in args.tasks:
            print(f"\n🎯 Task: {t.upper()}")
            td = tokenize_data(work_datasets[t]['texts'], work_datasets[t]['labels'], tokenizer, get_task_max_length(t, args.single_max_length, args.pair_max_length))
            vd = tokenize_data(work_datasets[t]['val_texts'], work_datasets[t]['val_labels'], tokenizer, get_task_max_length(t, args.single_max_length, args.pair_max_length))
            task_dir = os.path.join(args.output_dir, t) if args.output_dir else None
            train_model(model, make_loader(
                            td,
                            batch_size=args.batch_size,
                            shuffle=True,
                            args=args,
                            generator_seed=train_loader_seeds[t],
                        ),
                        make_loader(vd, batch_size=args.eval_batch_size, shuffle=False, args=args),
                        device, t, args.lr, args.epochs, gamma_sch, args.ortho_lambda,
                        args.gradient_accumulation_steps, shared_private_modules, output_dir=task_dir,
                        lora_plus_ratio=args.lora_plus_ratio if args.lora_plus else 1.0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, choices=['lora', 'shared_private_lora'], default='shared_private_lora')
    parser.add_argument("--model", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--tasks", nargs="+", default=["sst2", "cola", "mrpc", "qqp", "qnli", "rte", "mnli", "stsb"])
    parser.add_argument("--lora_r", type=int, default=1)
    parser.add_argument("--shared_r", type=int, default=15)
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "v_proj"],
                        help="Attention projection names to wrap; the default is q/v only")
    parser.add_argument("--gamma_final", type=float, default=1.0)
    parser.add_argument("--gamma_warmup_ratio", type=float, default=0.20)
    parser.add_argument("--gamma_schedule", type=str, choices=['linear', 'cosine'], default='cosine')
    parser.add_argument("--enable_mixing", action="store_true")
    parser.add_argument("--ortho_lambda", type=float, default=0.0)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--joint_sampling", type=str, choices=['proportional', 'balanced', 'weighted'], default='proportional')
    parser.add_argument("--task_sampling_power", type=float, default=1.0,
                        help=(
                            "Only used with --joint_sampling weighted. Task draw probability is "
                            "proportional to num_batches^power while keeping total micro-batches "
                            "equal to proportional sampling. power=1 is proportional in expectation; "
                            "power=0 is uniform over tasks."
                        ))
    parser.add_argument(
        "--task_sampling_multipliers", type=str, default="",
        help="Comma map of positive per-task draw multipliers, e.g. qnli:0.125",
    )
    parser.add_argument(
        "--max_micro_steps_per_epoch", type=int, default=0,
        help="Fixed microbatch horizon for the controlled-frequency run; 0 uses the natural total.",
    )
    parser.add_argument("--single_max_length", type=int, default=128)
    parser.add_argument("--pair_max_length", type=int, default=256)
    parser.add_argument("--max_train_samples_per_task", type=int, default=0, help="0 means use full train split")
    parser.add_argument("--max_val_samples_per_task", type=int, default=0, help="0 means use full validation split")
    parser.add_argument("--attn_implementation", type=str, choices=["flash_attention_2", "sdpa", "eager", "none"], default="flash_attention_2")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=None,
                        help=(
                            "Optional separate seed for train/val subsampling, per-task "
                            "DataLoader shuffle, and joint task-order sampling; model init "
                            "still uses --seed"
                        ))
    parser.add_argument("--output_dir", type=str, default="reproduced/qnli_training")
    parser.add_argument("--refine_epochs", type=int, default=0, help="Optional stage 2: freeze shared, tune task-specific")
    parser.add_argument("--shared_head", action="store_true",
                        help="Use single shared classification head (default: per-task heads)")
    parser.add_argument("--task_weight_type", type=str,
                        choices=['none', 'sqrt_inverse', 'inverse'], default='sqrt_inverse',
                        help="Loss weighting to compensate for task data imbalance")
    parser.add_argument("--refine_small_tasks_only", action="store_true",
                        help="Only run Stage 2 refinement on small tasks")
    parser.add_argument("--refine_small_task_threshold", type=int, default=20000,
                        help="Train-size threshold used with --refine_small_tasks_only")
    parser.add_argument("--refine_lr_scale", type=float, default=0.5,
                        help="Base learning-rate multiplier used during Stage 2 refinement")
    parser.add_argument("--refine_task_lr_scales", type=str, default="",
                        help="Optional comma map overriding refine LR scale per task, e.g. cola:0.125,mrpc:0.375")
    parser.add_argument("--refine_task_epochs", type=str, default="",
                        help="Optional comma map overriding refine epochs per task; use task:0 to skip")
    parser.add_argument("--refine_small_task_lr_boost", type=float, default=1.0,
                        help="Extra multiplier applied to small-task refinement learning rate")
    parser.add_argument("--refine_from_best_joint", action=argparse.BooleanOptionalAction, default=True,
                        help="Restore the best joint-train checkpoint before starting Stage 2 refinement")
    parser.add_argument("--shared_b_experts", type=int, default=2,
                        help="Number of shared B experts used to build per-task shared-B mixtures")
    parser.add_argument("--bmix_temperature", type=float, default=0.5,
                        help="Softmax temperature for task-specific shared-B mixture weights")
    parser.add_argument("--balanced_scaling", action="store_true",
                        help="Set task_alpha=task_r while keeping the B-mixture structure unchanged")
    parser.add_argument("--load_trainable_checkpoint", type=str, default="",
                        help="Warm-start trainable parameters from a best_joint_trainable.pt checkpoint")
    parser.add_argument("--skip_joint_train", action="store_true",
                        help="Skip Stage 1 joint training and refine directly from --load_trainable_checkpoint")
    parser.add_argument("--disable_task_residual_forward", action="store_true",
                        help="Eval/refine ablation: keep gamma unchanged but mask out all task-private residual branches")
    parser.add_argument("--lora_plus", action="store_true",
                        help="Use LoRA+-style larger LR for LoRA B / shared B experts")
    parser.add_argument("--lora_plus_ratio", type=float, default=8.0,
                        help="Multiplier for B/expert LR when --lora_plus is enabled")
    parser.add_argument("--lora_plus_refine", action="store_true",
                        help="Also apply LoRA+ param groups during Stage 2 refinement")
    parser.add_argument("--freeze_shared_joint", action="store_true",
                        help="Joint stage: freeze shared A/B experts/mixing and train task residuals + head")
    parser.add_argument("--freeze_task_joint", action="store_true",
                        help="Joint stage: freeze task residuals and train shared branch + head")
    parser.add_argument("--residual_constraint", choices=['none', 'normal', 'random_normal'], default='none',
                        help="Projected optimizer-step constraint for task residual factors")
    parser.add_argument("--constraint_seed", type=int, default=731)
    parser.add_argument("--use_glue_templates", action="store_true",
                        help="Reformat GLUE examples with short paper-style task templates")
    parser.add_argument("--label_word_head_init", action="store_true",
                        help="Initialize classification head rows from label-word token embeddings")
    args = parser.parse_args()
    
    set_deterministic(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    datasets = load_glue_data(args.tasks)
    # Load LLaMA tokenizer
    try: tokenizer = LlamaTokenizer.from_pretrained(args.model)
    except: tokenizer = AutoTokenizer.from_pretrained(args.model)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    run_experiment(args, device, datasets, tokenizer)

if __name__ == "__main__": main()
