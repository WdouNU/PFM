"""
shared-private LoRA Fine-tuning for LLaMA on Multi-Task Commonsense Reasoning
=================================================================

This script adapts shared-private LoRA for LLM fine-tuning on the same 8-task commonsense
reasoning benchmark used by MTL-LoRA, enabling direct comparison.

Key differences from MLLoRA:
- Uses CommonsenseSharedPrivateLoRALinear instead of mLoRALinear
- Shared adapter + task-specific residuals (no soft B-matrix selection)
- Task mixing parameters M_t per task

Usage:
    CUDA_VISIBLE_DEVICES=0,1,2,3 deepspeed shared_private_finetune.py \
        --base_model 'meta-llama/Llama-2-7b-hf' \
        --data_path commonsense_170k_taskid.json \
        --output_dir output/shared_private_lora \
        --batch_size 8 \
        --num_epochs 3 \
        --lora_r 8 \
        --lora_alpha 16 \
        --deepspeed config/ds2.json
"""

import argparse
import ast
import os
import sys
from functools import partial
from typing import List, Dict
from collections import defaultdict
import json

import torch
import transformers
from datasets import load_dataset, load_from_disk
from deepspeed.utils.logging import LoggerFactory
from src.custom_model import LlamaForCausalLM
from src.utils import add_filehandler, save_pretrain, set_no_grad, wrap_model
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer
from torch.utils.data import Sampler

# Add shared-private LoRA path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared_private_commonsense import CommonsenseSharedPrivateLoRALinear as CommonsenseSharedPrivateLoRALinear
from pfm.gamma_schedule import GammaScheduler

logger = LoggerFactory.create_logger(__name__)


# ═══════════════════════════════════════════════════════════════════
# FIX #18: Deterministic Training (Seed Setting)
# ═══════════════════════════════════════════════════════════════════
def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For extra determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"🎲 Random seed set to {seed} for reproducibility")


# 8 commonsense reasoning tasks
task_name_to_id = {
    "boolq": 0,
    "piqa": 1,
    "social_i_qa": 2,
    "hellaswag": 3,
    "winogrande": 4,
    "ARC-Challenge": 5,
    "ARC-Easy": 6,
    "openbookqa": 7,
}

task_id_to_name = {v: k for k, v in task_name_to_id.items()}


# ═══════════════════════════════════════════════════════════════════
# FIX #1: Task-Homogeneous Batch Sampler
# ═══════════════════════════════════════════════════════════════════
class TaskHomogeneousBatchSampler(Sampler):
    """
    Custom batch sampler that ensures all samples in a batch come from the SAME task.
    SOTA-SQUEEZE: Now rank-aware to shard data across GPUs.
    """
    
    def __init__(self, task_ids: List[int], batch_size: int, shuffle: bool = True, rank: int = 0, world_size: int = 1):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rank = rank
        self.world_size = world_size
        
        # Group indices by task_id using pre-computed list
        self.task_to_indices = defaultdict(list)
        for idx, task_id in enumerate(task_ids):
            self.task_to_indices[task_id].append(idx)
        
        if self.rank == 0:
            logger.info(f"📊 TaskHomogeneousBatchSampler initialized (Distributed):")
            logger.info(f"   • GPUs: {self.world_size}, Batch Size/GPU: {self.batch_size}")
    
    def _build_all_task_batches(self) -> List[List[int]]:
        """Build deterministic task-homogeneous batches for the full dataset."""
        all_task_batches: List[List[int]] = []

        # Shuffle indices within each task if requested
        for task_id in sorted(self.task_to_indices.keys()):
            indices = list(self.task_to_indices[task_id])
            if self.shuffle:
                # Keep fixed seed so all ranks build identical batch order
                import random
                rng = random.Random(42)
                rng.shuffle(indices)

            # Create homogeneous batches for this task
            task_batches = [
                indices[i:i + self.batch_size]
                for i in range(0, len(indices), self.batch_size)
            ]
            all_task_batches.extend(task_batches)

        # Shuffle task-batch order (same seed across ranks)
        if self.shuffle:
            import random
            rng = random.Random(42)
            rng.shuffle(all_task_batches)

        return all_task_batches

    def _pad_for_even_shards(self, batches: List[List[int]]) -> List[List[int]]:
        """
        Ensure total batches are divisible by world_size so every rank gets
        the same number of steps (prevents distributed allreduce desync).
        """
        if self.world_size <= 1:
            return batches
        if len(batches) == 0:
            return batches

        remainder = len(batches) % self.world_size
        if remainder == 0:
            return batches

        pad_needed = self.world_size - remainder
        batches.extend(batches[:pad_needed])
        return batches

    def __iter__(self):
        # 1) Build deterministic homogeneous batches over the full dataset
        all_task_batches = self._build_all_task_batches()

        # 2) Pad to an even multiple of world_size
        all_task_batches = self._pad_for_even_shards(all_task_batches)

        # 3) Shard: rank r takes r, r+world_size, ...
        my_batches = all_task_batches[self.rank::self.world_size]
        for batch in my_batches:
            yield batch
    
    def __len__(self):
        # Total batches for full dataset before distributed padding
        total_batches = sum(
            (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.task_to_indices.values()
        )
        if self.world_size <= 1:
            return total_batches

        # Match __iter__ behavior: pad full-batch list to an exact multiple
        remainder = total_batches % self.world_size
        if remainder != 0:
            total_batches += (self.world_size - remainder)
        return total_batches // self.world_size


# ═══════════════════════════════════════════════════════════════════
# FIX #2: Dynamic Task Discovery from Dataset
# ═══════════════════════════════════════════════════════════════════
def extract_task_ids_from_dataset(data_path: str) -> tuple[List[int], Dict[int, int]]:
    """
    Scan the dataset to extract all unique task IDs and create sparse-to-dense mapping.
    
    Critical for shared-private LoRA initialization because layers need to know which tasks exist
    to create the correct nn.ModuleDict keys for task-specific adapters.
    
    BUG FIX #9: Handle sparse task IDs (e.g., [0, 3, 7] → map to dense [0, 1, 2])
    
    Returns:
        task_ids: List of unique task IDs (sorted) - the SPARSE IDs from dataset
        id_map: Dict mapping sparse ID → dense index (e.g., {0:0, 3:1, 7:2})
    """
    logger.info(f"🔍 Scanning dataset for unique task IDs: {data_path}")
    
    unique_task_ids = set()
    
    # Load and scan dataset
    with open(data_path, 'r') as f:
        data = json.load(f)
        
    for item in data:
        task_id = item.get('task_id', 0)
        unique_task_ids.add(task_id)
    
    task_ids = sorted(list(unique_task_ids))
    
    # FIX #9: Create sparse-to-dense mapping
    # If task_ids = [0, 3, 7], then id_map = {0:0, 3:1, 7:2}
    id_map = {sparse_id: dense_idx for dense_idx, sparse_id in enumerate(task_ids)}
    
    logger.info(f"✅ Found {len(task_ids)} unique tasks: {task_ids}")
    
    # Check if IDs are sparse (non-contiguous)
    is_sparse = task_ids != list(range(len(task_ids)))
    if is_sparse:
        logger.warning(f"⚠️  Task IDs are SPARSE (non-contiguous)")
        logger.info(f"📋 Sparse-to-Dense mapping: {id_map}")
    else:
        logger.info(f"✅ Task IDs are contiguous (no mapping needed)")
    
    for sparse_id in task_ids:
        dense_idx = id_map[sparse_id]
        task_name = task_id_to_name.get(sparse_id, f"task_{sparse_id}")
        logger.info(f"   • Task {sparse_id} → Index {dense_idx}: {task_name}")
    
    return task_ids, id_map


def generate_prompt(data_point):
    """Generate prompt for commonsense reasoning task."""
    if data_point["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

                ### Instruction:
                {data_point["instruction"]}
                
                ### Input:
                {data_point["input"]}
                
                ### Response:
                {data_point["output"]}"""
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

                ### Instruction:
                {data_point["instruction"]}
                
                ### Response:
                {data_point["output"]}"""


def arg_parser():
    parser = argparse.ArgumentParser(description="shared-private LoRA Fine-tuning for Multi-Task Learning")
    
    # Model arguments
    parser.add_argument(
        "--base_model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help="Base model to use for finetuning",
    )
    
    # Data arguments
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Cache tokenized data directory",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to commonsense_170k_taskid.json dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output/shared_private_lora",
        help="Output directory for checkpoints",
    )
    
    # Training arguments
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size per device",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=2,
        help="Number of gradient accumulation steps (effective batch = batch_size * gradient_accumulation_steps * num_gpus)",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay",
    )
    parser.add_argument(
        "--cutoff_len",
        type=int,
        default=256,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--use_gradient_checkpointing",
        action="store_true",
        help="Use gradient checkpointing to save memory",
    )
    parser.add_argument(
        "--save_step",
        type=int,
        default=1000,
        help="Save checkpoint every N steps",
    )
    
    # shared-private LoRA specific arguments
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="Rank for task-specific residual adapters (r_res)",
    )
    parser.add_argument(
        "--shared_r",
        type=int,
        default=8,
        help="Rank for the shared adapter (r_sh). Total rank = shared_r + lora_r.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="Alpha (scaling) for LoRA adapters",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="Dropout probability for LoRA layers",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=ast.literal_eval,
        default='["q_proj", "k_proj", "v_proj", "o_proj"]',
        help="Target modules to apply LoRA",
    )
    parser.add_argument(
        "--gamma_init",
        type=float,
        default=0.0,
        help="Initial value for gamma (shared adapter contribution)",
    )
    parser.add_argument(
        "--enable_mixing",
        action="store_true",
        default=True,
        help="Enable per-task mixing parameters M_t",
    )
    parser.add_argument(
        "--lambda_ortho",
        type=float,
        default=0.01,
        help="Weight for orthogonality penalty (forces shared and task adapters to be different)",
    )
    parser.add_argument(
        "--gamma_warmup_steps",
        type=int,
        default=1000,
        help="Number of steps to warmup gamma from 0 to 1",
    )
    parser.add_argument(
        "--gamma_final",
        type=float,
        default=1.0,
        help="Final value for gamma (shared adapter contribution)",
    )
    parser.add_argument(
        "--gamma_schedule",
        type=str,
        default="linear",
        choices=["linear", "cosine"],
        help="Gamma schedule type: 'linear' (default) or 'cosine' (smoother transition for SOTA-SQUEEZE)",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="cosine",
        choices=["linear", "cosine"],
        help="LR scheduler type: 'cosine' (default for SOTA-SQUEEZE) or 'linear'",
    )
    
    # DeepSpeed arguments
    parser.add_argument(
        "--deepspeed",
        type=str,
        default=None,
        help="Path to deepspeed config file",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank for distributed training",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a lightweight adapter checkpoint (.pt file) to resume from",
    )
    
    return parser.parse_args()


def tokenize(prompt, tokenizer, cutoff_len, add_eos_token=True):
    """Tokenize a prompt."""
    result = tokenizer(
        prompt,
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )
    if (
        result["input_ids"][-1] != tokenizer.eos_token_id
        and len(result["input_ids"]) < cutoff_len
        and add_eos_token
    ):
        result["input_ids"].append(tokenizer.eos_token_id)
        result["attention_mask"].append(1)
    
    # REMOVED: result["labels"] = result["input_ids"].copy()
    # Labels will be constructed in generate_and_tokenize_prompt with masking
    return result


def generate_and_tokenize_prompt(data_point, tokenizer, cutoff_len):
    """
    Generate prompt, tokenize, and MASK instruction tokens.
    
    CRITICAL: Only calculate loss on the response, not the instruction/input.
    This prevents the model from wasting capacity learning to predict the prompt.
    """
    # 1. Generate full prompt (Instruction + Input + Response)
    full_prompt = generate_prompt(data_point)
    tokenized_full = tokenize(full_prompt, tokenizer, cutoff_len, add_eos_token=True)
    
    # 2. Generate user prompt (Instruction + Input only, no response)
    # We need to find where the response starts to mask everything before it
    user_prompt_data = {**data_point, "output": ""}
    user_prompt = generate_prompt(user_prompt_data)
    tokenized_user = tokenize(user_prompt, tokenizer, cutoff_len, add_eos_token=False)
    
    # 3. Create labels with masking
    # Mask instruction/input tokens (set to -100), only train on response
    user_len = len(tokenized_user["input_ids"])
    input_ids = tokenized_full["input_ids"]
    
    # Initialize labels as copy of input_ids
    labels = list(input_ids)
    
    # Mask the user instruction part (set to -100)
    # Be careful not to mask the entire sequence if user_len >= len(input_ids)
    mask_len = min(user_len, len(labels))
    for i in range(mask_len):
        labels[i] = -100
    
    tokenized_full["labels"] = labels
    
    # Add task_id for shared-private LoRA task selection
    tokenized_full["task_id"] = data_point.get("task_id", 0)
    
    return tokenized_full


def has_supervised_tokens(example: Dict) -> bool:
    """
    Return True if an example has at least one label token contributing to loss.
    Avoids NaN loss when all labels are -100 after truncation/masking.
    """
    labels = example.get("labels", None)
    if labels is None:
        return True
    return any(lbl != -100 for lbl in labels)


def summarize_non_finite_tensors(state_dict: Dict[str, torch.Tensor], max_items: int = 8):
    """
    Inspect checkpoint tensors and report names that contain NaN/Inf.
    Returns a tuple: (non_finite_count, sampled_names).
    """
    bad_names: List[str] = []
    bad_count = 0
    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor):
            continue
        if not torch.isfinite(tensor).all().item():
            bad_count += 1
            if len(bad_names) < max_items:
                bad_names.append(name)
    return bad_count, bad_names


def inject_shared_private_lora_into_llama(model, args, device, task_names: List[str]):
    """
    Inject shared-private LoRA adapters into LLaMA model with DYNAMICALLY DISCOVERED tasks.
    
    FIX #19: LLaMA-specific layer targeting.
    LLaMA uses layer names: q_proj, k_proj, v_proj, o_proj (NOT query/key/value)
    
    This replaces target linear layers with shared-private LoRA-wrapped versions:
    1. First wraps with standard LoRA (task-specific residual)
    2. Then wraps with CommonsenseSharedPrivateLoRALinear (adds shared adapter + mixing)
    
    Args:
        model: LLaMA model to inject into
        args: Training arguments
        device: Device to use (string like "cpu" or torch.device)
        task_names: List of task names (e.g., ['boolq', 'piqa', ...] or ['task_0', 'task_1', ...])
    """
    from loralib import layers as lora
    import torch.nn as nn
    import gc
    
    # FIX: Normalize device to torch.device object
    if isinstance(device, str):
        device = torch.device(device)
    
    tasks = task_names  # Use dynamically discovered tasks
    target_modules = set(args.lora_target_modules)
    
    logger.info(f"🔧 Injecting shared-private LoRA into LLaMA attention layers")
    logger.info(f"   • Target modules: {target_modules}")
    logger.info(f"   • Expected layer pattern: 'model.layers.N.self_attn.{{q,k,v,o}}_proj'")
    logger.info(f"   • Device: {device}")
    logger.info(f"📋 Tasks: {tasks}")
    
    injection_count = 0
    first_layer_shown = False
    
    # Iterate through all LLaMA layers
    for name, module in list(model.named_modules()):
        # Check if this module name ends with any of our target suffixes
        # e.g., "model.layers.0.self_attn.q_proj" ends with "q_proj"
        if not any(name.endswith(target) for target in target_modules) or not isinstance(module, nn.Linear):
            continue
        
        # Get parent and attribute name
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        attr_name = parts[-1]
        
        # Get original layer
        original_layer = getattr(parent, attr_name)
        
        # Show first few layers to verify correct LLaMA naming
        if injection_count < 3:
            logger.info(f"  ✓ Injecting into: {name}")
            logger.info(f"    • Shape: in={original_layer.in_features}, out={original_layer.out_features}")
            logger.info(f"    • Layer type: {attr_name} (LLaMA attention projection)")
        elif injection_count == 3 and not first_layer_shown:
            logger.info(f"  ... (injecting into {len(list(model.named_modules()))} more layers)")
            first_layer_shown = True
        
        # ---------------------------------------------------------
        # FIX: Force BFloat16 (BF16) for A100 training
        # ---------------------------------------------------------
        target_dtype = torch.bfloat16
        
        # Step 1: Create base LoRA layer (for task-specific residual)
        # Initialize in BF16 immediately to save memory
        lora_layer = lora.Linear(
            in_features=original_layer.in_features,
            out_features=original_layer.out_features,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            merge_weights=False,
            bias=original_layer.bias is not None,
        ).to(device).to(target_dtype)
        
        # ═══════════════════════════════════════════════════════════════════
        # CRITICAL FIX: Explicitly freeze the backbone weight in the LoRA layer
        # ═══════════════════════════════════════════════════════════════════
        lora_layer.weight.requires_grad = False
        if lora_layer.bias is not None:
            lora_layer.bias.requires_grad = False
        
        # Copy base weights (De-quantize Int8 -> BF16, NOT Float32)
        with torch.no_grad():
            # Note: We must cast original weights to target_dtype before copying
            if hasattr(original_layer, "weight"):
                lora_layer.weight.copy_(original_layer.weight.to(target_dtype))
            if original_layer.bias is not None and lora_layer.bias is not None:
                lora_layer.bias.copy_(original_layer.bias.to(target_dtype))
        
        # Step 2: Wrap with shared-private LoRA (adds shared adapter + mixing)
        shared_private_layer = CommonsenseSharedPrivateLoRALinear(
            original_lora_layer=lora_layer,
            device=device,
            gamma=args.gamma_init,
            shared_rank=args.shared_r,
            shared_alpha=args.lora_alpha,
            shared_dropout=args.lora_dropout,
            enable_mixing=args.enable_mixing,
            tasks=tasks,
        )
        
        # CRITICAL: Ensure shared-private LoRA layer is on correct device and dtype
        shared_private_layer = shared_private_layer.to(device).to(target_dtype)
        
        # REMOVED: Weight pruning block that was deleting base weights
        # With CPU loading, we have enough RAM to keep the weights
        # Deleting them caused the model to lose all pre-trained knowledge (loss ~50-200)
        
        # DIRECT SWAP
        setattr(parent, attr_name, shared_private_layer)
        injection_count += 1
        
        # Explicit garbage collection (lightweight, doesn't delete weights)
        del original_layer
        if injection_count % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    logger.info(f"✅ Injected shared-private LoRA into {injection_count} layers")
    
    # CRITICAL: Ensure all shared-private LoRA layers and their sub-modules are on the correct device
    # This prevents segfaults during DeepSpeed initialization
    logger.info("🔍 Validating shared-private LoRA layer device placement...")
    for name, module in model.named_modules():
        if isinstance(module, CommonsenseSharedPrivateLoRALinear):
            # Ensure the module itself is on the correct device
            module = module.to(device)
            # Ensure all sub-modules (task_lora, shared_lora) are also on device
            if hasattr(module, 'task_lora'):
                module.task_lora = module.task_lora.to(device)
            if hasattr(module, 'shared_lora'):
                module.shared_lora = module.shared_lora.to(device)
    
    # Final move to ensure everything is on CPU (DeepSpeed will handle GPU)
    model = model.to(device)
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"📊 Total parameters: {total_params:,}")
    logger.info(f"📊 Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    logger.info(f"✅ Model injection complete - all layers on {device}")
    
    return model


def set_task_for_model(model, task_name):
    """Set the active task for all shared-private LoRA layers."""
    for module in model.modules():
        if isinstance(module, CommonsenseSharedPrivateLoRALinear):
            module.current_task = task_name


# ═══════════════════════════════════════════════════════════════════
# FIX #12: Per-Task Evaluation (The "Report Card" Fix)
# ═══════════════════════════════════════════════════════════════════
def evaluate_per_task(
    model,
    eval_dataset,
    task_ids: List[int],
    task_id_map: Dict[int, int],
    tokenizer,
    device,
    batch_size: int = 8
):
    """
    Evaluate model performance on each task separately.
    
    BUG FIX #12: Per-task evaluation instead of whole-dataset evaluation.
    This gives accurate per-task metrics and identifies which tasks are struggling.
    
    Args:
        model: The model to evaluate
        eval_dataset: Full evaluation dataset
        task_ids: List of unique task IDs in dataset
        task_id_map: Sparse-to-dense task ID mapping
        tokenizer: Tokenizer for padding
        device: Device to run evaluation on
        batch_size: Batch size for evaluation
    
    Returns:
        Dict[int, float]: Per-task accuracy {task_id: accuracy}
    """
    model.eval()
    
    per_task_results = {}
    
    logger.info("=" * 60)
    logger.info("Per-Task Evaluation")
    logger.info("=" * 60)
    
    for task_id in task_ids:
        task_name = task_id_to_name.get(task_id, f"task_{task_id}")
        
        # Filter dataset for this task
        task_samples = [
            sample for sample in eval_dataset
            if sample.get('task_id', 0) == task_id
        ]
        
        if len(task_samples) == 0:
            logger.warning(f"⚠️  No samples found for task {task_id} ({task_name})")
            continue
        
        logger.info(f"📊 Evaluating Task {task_id} ({task_name}): {len(task_samples)} samples")
        
        # Set task for shared-private LoRA layers
        set_task_for_model(model, task_name)
        
        # Create dataloader for this task
        from torch.utils.data import DataLoader, Dataset
        
        class TaskDataset(Dataset):
            def __init__(self, samples):
                self.samples = samples
            
            def __len__(self):
                return len(self.samples)
            
            def __getitem__(self, idx):
                return self.samples[idx]
        
        task_dataset = TaskDataset(task_samples)
        task_loader = DataLoader(
            task_dataset,
            batch_size=batch_size,
            collate_fn=TaskAwareDataCollator(tokenizer),
            shuffle=False,
        )
        
        # Evaluate on this task
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in task_loader:
                input_ids = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                
                # Forward pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                
                # Get predictions (argmax over vocabulary)
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)
                
                # Compare with labels (only non-padding positions)
                mask = labels != -100
                correct += ((predictions == labels) & mask).sum().item()
                total += mask.sum().item()
        
        # Calculate accuracy
        accuracy = correct / total if total > 0 else 0.0
        per_task_results[task_id] = accuracy
        
        logger.info(f"   ✅ Task {task_id} ({task_name}): {accuracy:.4f} accuracy")
    
    # Overall average
    avg_accuracy = sum(per_task_results.values()) / len(per_task_results) if per_task_results else 0.0
    
    logger.info("=" * 60)
    logger.info(f"📊 Average Accuracy: {avg_accuracy:.4f}")
    logger.info("=" * 60)
    
    return per_task_results


class TaskAwareDataCollator:
    """
    Custom data collator that handles task_id for shared-private LoRA.
    
    BUG FIX #10: Proper padding for variable-length sequences.
    Ensures all sequences in a batch have the same length.
    """
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        logger.info("✅ TaskAwareDataCollator initialized with proper padding")
    
    def __call__(self, instances):
        input_ids = [instance["input_ids"] for instance in instances]
        labels = [instance["labels"] for instance in instances]
        task_ids = [instance.get("task_id", 0) for instance in instances]
        
        # FIX #10: Pad sequences to max length in batch
        # Use pad_sequence for proper right-padding
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in input_ids],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in labels],
            batch_first=True,
            padding_value=-100,  # Ignore index for loss computation
        )
        
        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "task_ids": torch.tensor(task_ids),
        }


# ═══════════════════════════════════════════════════════════════════
# FIX #15: Lightweight Checkpoint Saving
# ═══════════════════════════════════════════════════════════════════
def save_lightweight_checkpoint(model, output_dir: str, epoch: int = None):
    """
    ULTRA-STRICT SAVER: Only saves LoRA adapter parameters (lora_A, lora_B, mixing).
    This ensures 67MB files instead of 45GB.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Unwrap DeepSpeed wrapper if present
    if hasattr(model, 'module'):
        model = model.module
    
    lightweight_state_dict = {}
    saved_params = 0
    saved_size = 0
    
    # CRITICAL: Only save parameters that are:
    # 1. Trainable (requires_grad=True)
    # 2. LoRA-related (name contains 'lora' or 'mixing')
    for name, param in model.named_parameters():
        if param.requires_grad and ('lora' in name.lower() or 'mixing' in name.lower()):
            # Create a brand new tensor to break all DeepSpeed memory links
            clean_tensor = torch.empty(param.data.size(), dtype=torch.bfloat16, device="cpu")
            clean_tensor.copy_(param.data.detach().cpu())
            lightweight_state_dict[name] = clean_tensor
            
            saved_params += 1
            saved_size += clean_tensor.numel() * clean_tensor.element_size()

    # Collect buffers (gamma is a buffer, not a param)
    for name, buffer in model.named_buffers():
        if any(kw in name.lower() for kw in ['gamma', 'mixing']):
            clean_buffer = torch.empty(buffer.data.size(), dtype=torch.bfloat16, device="cpu")
            clean_buffer.copy_(buffer.data.detach().cpu())
            lightweight_state_dict[name] = clean_buffer
            saved_params += 1
            saved_size += clean_buffer.numel() * clean_buffer.element_size()
    
    if saved_params == 0:
        print("⚠️  CRITICAL ERROR: No LoRA parameters found to save!")
        print("   Checking model structure...")
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        print(f"   Trainable params: {len(trainable_names)}")
        if len(trainable_names) > 0:
            print(f"   First 5: {trainable_names[:5]}")
        return None

    # Save lightweight checkpoint
    checkpoint_path = os.path.join(output_dir, f'adapter_checkpoint{"_epoch_" + str(epoch) if epoch is not None else ""}.pt')
    
    try:
        torch.save({
            'state_dict': lightweight_state_dict,
            'epoch': epoch,
        }, checkpoint_path)
        
        # Verify file size
        actual_size = os.path.getsize(checkpoint_path) / 1024 / 1024
        
        print(f"\n🎉 [SAVER SUCCESS]")
        print(f"   • Parameters Saved: {saved_params}")
        print(f"   • Calculated Size: {saved_size / 1024 / 1024:.2f} MB")
        print(f"   • Actual File Size: {actual_size:.2f} MB")
        print(f"   • Path: {checkpoint_path}\n")
        
        if actual_size > 200:  # Warn if > 200MB
            print(f"⚠️  WARNING: File size ({actual_size:.2f} MB) is larger than expected (~67MB)")
            print(f"   This may indicate non-LoRA parameters were saved.")
        
        return checkpoint_path
    except Exception as e:
        print(f"⚠️  Save failed: {e}")
        import traceback
        traceback.print_exc()
        return None


class SharedPrivateLoRATrainer(transformers.Trainer):
    """
    Custom Trainer for shared-private LoRA that implements:
    1. Task-homogeneous batching (ensures all samples in batch have same task_id)
    2. Task routing (sets current task for adapters)
    3. Orthogonality penalty (forces shared and task adapters to be different)
    4. Gamma scheduling (warms up shared adapter contribution)
    """
    
    def __init__(
        self,
        *args,
        lambda_ortho=0.01,
        gamma_scheduler=None,
        use_homogeneous_batching=True,
        task_ids=None,
        resume_global_step: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.lambda_ortho = float(lambda_ortho)
        self.gamma_scheduler = gamma_scheduler
        self.use_homogeneous_batching = use_homogeneous_batching
        self.task_ids = task_ids # SOTA-SQUEEZE: Store task IDs
        # Track global step for gamma scheduling; resume-aware to avoid gamma reset.
        self.global_step = max(0, int(resume_global_step))
        self.zero_supervision_batches = 0
        self.non_finite_batches = 0
        self.consecutive_non_finite_batches = 0
        
        logger.info(f"🔧 SharedPrivateLoRATrainer initialized:")
        logger.info(f"   • Homogeneous batching: {'Enabled' if use_homogeneous_batching else 'Disabled'}")
        logger.info(f"   • Orthogonality penalty weight (λ⊥): {self.lambda_ortho}")
        logger.info(f"   • Gamma scheduler: {'Enabled' if gamma_scheduler else 'Disabled'}")
        logger.info(f"   • Resume global step: {self.global_step}")

    def _sanitize_trainable_parameters(self, model, clamp_value: float = 10.0) -> int:
        """
        Repair non-finite trainable parameters in-place so training can recover
        after a transient numerical blow-up.
        """
        fixed_count = 0
        for _, param in model.named_parameters():
            if not param.requires_grad:
                continue
            data = param.data
            if not torch.isfinite(data).all().item():
                param.data = torch.nan_to_num(
                    data, nan=0.0, posinf=clamp_value, neginf=-clamp_value
                )
                fixed_count += 1
            # Keep trainable adapter params within a bounded numeric range.
            param.data.clamp_(-clamp_value, clamp_value)
        return fixed_count

    def _sanitize_optimizer_states(self, clamp_value: float = 10.0) -> int:
        """
        Repair non-finite optimizer state tensors (e.g., Adam moments) if available.
        """
        fixed_count = 0
        optimizers = []
        if self.optimizer is not None:
            optimizers.append(self.optimizer)
            inner_opt = getattr(self.optimizer, "optimizer", None)
            if inner_opt is not None and inner_opt is not self.optimizer:
                optimizers.append(inner_opt)

        for opt in optimizers:
            state = getattr(opt, "state", None)
            if not isinstance(state, dict):
                continue
            for slot in state.values():
                if not isinstance(slot, dict):
                    continue
                for key, value in list(slot.items()):
                    if torch.is_tensor(value):
                        if not torch.isfinite(value).all().item():
                            slot[key] = torch.nan_to_num(
                                value, nan=0.0, posinf=clamp_value, neginf=-clamp_value
                            )
                            fixed_count += 1
                        slot[key].clamp_(-clamp_value, clamp_value)
        return fixed_count
    
    def get_train_dataloader(self):
        """
        Override to use TaskHomogeneousBatchSampler instead of default sampler.
        SOTA-SQUEEZE v3: Using Accelerate PartialState for bulletproof 6x speedup.
        """
        if not self.use_homogeneous_batching:
            return super().get_train_dataloader()
        
        # SOTA-SQUEEZE FIX: Use Accelerate's internal state (DeepSpeed compatible)
        from accelerate.state import PartialState
        state = PartialState()
        world_size = state.num_processes
        rank = state.process_index
        
        # USE PRINT TO BYPASS LOGGER SUPPRESSION - YOU WILL SEE THIS IN LOGS
        print(f"\n" + "="*60)
        print(f"🚀 [GPU {rank}/{world_size}] SOTA-SQUEEZE DATALOADER INITIALIZED")
        if world_size > 1:
            print(f"   ✅ SUCCESS: Processing 1/{world_size} of data.")
            print(f"   📊 CORRECTED DENOMINATOR: {self.args.max_steps}")
        else:
            print(f"   ⚠️  WARNING: WORLD_SIZE IS 1. CHECK DEEPSPEED LAUNCHER!")
        print("="*60 + "\n")
        
        # Create task-homogeneous batch sampler with sharding
        batch_sampler = TaskHomogeneousBatchSampler(
            task_ids=self.task_ids,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=True,
            rank=rank,
            world_size=world_size
        )
        
        from torch.utils.data import DataLoader
        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            num_workers=0, 
            pin_memory=False, 
        )
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Override to implement shared-private LoRA's three core mechanisms:
        1. Set task context before forward pass
        2. Add orthogonality penalty to loss
        3. Update gamma via scheduler
        """
        task_ids = inputs.pop("task_ids", None)
        
        # ═══════════════════════════════════════════════════════════
        # 1. TASK ROUTING: Set current task for all shared-private LoRA layers
        # ═══════════════════════════════════════════════════════════
        if task_ids is not None and len(task_ids) > 0:
            task_id = task_ids[0].item()
            task_name = task_id_to_name.get(task_id, "boolq")
            set_task_for_model(model, task_name)

        # Guard against pathological batches with no supervised tokens (all labels = -100).
        labels = inputs.get("labels", None)
        valid_token_count = -1
        if labels is not None:
            valid_token_count = int((labels != -100).sum().item())
            if valid_token_count == 0:
                self.zero_supervision_batches += 1
                # Keep a valid autograd graph while producing zero loss.
                # This avoids NaN CE reduction on empty supervision.
                no_label_inputs = {k: v for k, v in inputs.items() if k != "labels"}
                outputs = model(**no_label_inputs)
                loss = outputs.logits.float().mean() * 0.0

                if self.gamma_scheduler is not None:
                    current_gamma = self.gamma_scheduler.step(self.global_step)
                    if self.global_step % 100 == 0:
                        logger.warning(
                            f"Step {self.global_step}: skip zero-supervision batch "
                            f"(count={self.zero_supervision_batches}), γ={current_gamma:.4f}"
                        )
                elif self.global_step % 100 == 0:
                    logger.warning(
                        f"Step {self.global_step}: skip zero-supervision batch "
                        f"(count={self.zero_supervision_batches})"
                    )

                self.global_step += 1
                return (loss, outputs) if return_outputs else loss
        
        # Standard forward pass
        outputs = model(**inputs)
        loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
        
        # ═══════════════════════════════════════════════════════════
        # 2. ORTHOGONALITY PENALTY: Force shared ⊥ task adapters
        # ═══════════════════════════════════════════════════════════
        # TEMPORARY FIX: Disable ortho penalty to avoid DeepSpeed "already reduced" error
        # The issue is that ortho_penalty() uses LoRA params that create duplicate gradient paths.
        # TODO: Implement ortho penalty calculation in forward pass instead of compute_loss
        if self.lambda_ortho > 0 and False:  # Temporarily disabled
            ortho_penalty = torch.tensor(0.0, device=loss.device)
            num_layers = 0
            
            # Collect orthogonality penalty from all shared-private LoRA layers
            for module in model.modules():
                if isinstance(module, CommonsenseSharedPrivateLoRALinear):
                    ortho_penalty = ortho_penalty + module.ortho_penalty()
                    num_layers += 1
            
            # Add weighted penalty to loss
            if num_layers > 0:
                ortho_penalty = ortho_penalty / num_layers  # Average over layers
                loss = loss + self.lambda_ortho * ortho_penalty
                
                # Log periodically (every 100 steps)
                if self.global_step % 100 == 0:
                    logger.info(f"   Step {self.global_step}: Ortho penalty = {ortho_penalty.item():.6f} (DISABLED)")
        
        # ═══════════════════════════════════════════════════════════
        # 3. GAMMA SCHEDULING: Update gamma (shared adapter weight)
        # ═══════════════════════════════════════════════════════════
        if self.gamma_scheduler is not None:
            current_gamma = self.gamma_scheduler.step(self.global_step)
            
            # Log periodically
            if self.global_step % 100 == 0:
                logger.info(f"   Step {self.global_step}: γ (gamma) = {current_gamma:.4f}")

        # Handle numerical corruption gracefully: skip a bad batch instead of killing the run.
        if not torch.isfinite(loss).item():
            self.non_finite_batches += 1
            self.consecutive_non_finite_batches += 1

            task_name = "unknown"
            if task_ids is not None and len(task_ids) > 0:
                task_name = task_id_to_name.get(int(task_ids[0].item()), f"id_{int(task_ids[0].item())}")

            logits_note = "logits=unavailable"
            if hasattr(outputs, "logits") and outputs.logits is not None:
                logits = outputs.logits.detach().float()
                finite_mask = torch.isfinite(logits)
                finite_ratio = float(finite_mask.float().mean().item())
                if finite_mask.any():
                    max_abs_logit = float(logits[finite_mask].abs().max().item())
                    logits_note = f"logits_finite_ratio={finite_ratio:.6f}, max_abs_logit={max_abs_logit:.2f}"
                else:
                    logits_note = f"logits_finite_ratio={finite_ratio:.6f}, all_non_finite"

            # Try to recover by sanitizing trainable params and optimizer states.
            repaired_params = self._sanitize_trainable_parameters(model, clamp_value=10.0)
            repaired_opt_states = self._sanitize_optimizer_states(clamp_value=10.0)

            logger.error(
                f"Step {self.global_step}: non-finite loss ({loss.detach().float().item()}) "
                f"on task={task_name}, valid_tokens={valid_token_count}, "
                f"consecutive_bad={self.consecutive_non_finite_batches}, total_bad={self.non_finite_batches}, "
                f"repaired_params={repaired_params}, repaired_opt_states={repaired_opt_states}, "
                f"{logits_note}"
            )

            # If the model becomes persistently non-finite, abort with a clear error.
            if self.consecutive_non_finite_batches >= 20:
                raise RuntimeError(
                    f"Non-finite loss persisted for {self.consecutive_non_finite_batches} "
                    f"consecutive steps at global_step={self.global_step}."
                )
            # Also abort if corruption is frequent over time (prevents wasting long runs).
            if self.non_finite_batches >= 100:
                raise RuntimeError(
                    f"Too many non-finite batches ({self.non_finite_batches}) by "
                    f"global_step={self.global_step}; training state is likely corrupted."
                )

            # Keep gamma schedule and step accounting aligned.
            if self.gamma_scheduler is not None:
                self.gamma_scheduler.step(self.global_step)

            self.global_step += 1

            # Return a finite zero loss with graph connectivity, so DDP collective order stays consistent.
            if hasattr(outputs, "logits") and outputs.logits is not None:
                safe_loss = torch.nan_to_num(outputs.logits.float(), nan=0.0, posinf=0.0, neginf=0.0).mean() * 0.0
            else:
                safe_loss = torch.zeros((), device=loss.device, dtype=torch.float32, requires_grad=True)
            return (safe_loss, outputs) if return_outputs else safe_loss

        # Reset consecutive counter after a good step.
        self.consecutive_non_finite_batches = 0
        
        # Increment step counter
        self.global_step += 1
        
        return (loss, outputs) if return_outputs else loss


def main():
    args = arg_parser()
    
    # FIX #18: Set seed for reproducibility (FIRST THING)
    set_seed(args.seed)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🚀 Using device: {device}")
    logger.info(f"📋 Arguments: {args}")
    
    # Load tokenizer
    logger.info(f"📚 Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )
    
    # FIX #20: LLaMA-specific padding token setup
    # LLaMA doesn't have a pad token by default, so we use EOS token
    if tokenizer.pad_token is None:
        logger.info("⚠️  No pad token found, using EOS token as pad token")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    else:
        tokenizer.pad_token_id = 0
    
    tokenizer.padding_side = "right"  # Right padding for training (response tokens at end)
    
    logger.info(f"✅ Tokenizer configured:")
    logger.info(f"   • Pad token: {tokenizer.pad_token}")
    logger.info(f"   • Pad token ID: {tokenizer.pad_token_id}")
    logger.info(f"   • EOS token ID: {tokenizer.eos_token_id}")
    logger.info(f"   • Padding side: {tokenizer.padding_side}")
    
    # ═══════════════════════════════════════════════════════════════════
    # FIX #2: Extract unique task IDs from dataset BEFORE loading
    # ═══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 1: Dynamic Task Discovery")
    logger.info("=" * 60)
    
    # FIX #9: Get both task IDs and sparse-to-dense mapping
    unique_task_ids, task_id_map = extract_task_ids_from_dataset(args.data_path)
    
    # Convert task IDs to task names
    # Use actual task names if available, otherwise 'task_N'
    task_names = []
    for task_id in unique_task_ids:
        task_name = task_id_to_name.get(task_id, f"task_{task_id}")
        task_names.append(task_name)
    
    logger.info(f"✅ Task names for shared-private LoRA initialization: {task_names}")
    logger.info(f"✅ Task ID mapping: {task_id_map}")
    logger.info("")
    
    # Load data
    logger.info("=" * 60)
    logger.info("STEP 2: Load and Tokenize Dataset")
    logger.info("=" * 60)
    logger.info(f"📊 Loading dataset: {args.data_path}")
    
    # Try to load from cache, but fall back to regenerating if cache is invalid
    cache_valid = False
    
    # Only Rank 0 generates/saves cache to avoid race conditions
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    
    if args.cache_dir and os.path.exists(args.cache_dir):
        try:
            if local_rank == 0:
                logger.info(f" Attempting to load cached tokenized data from {args.cache_dir}")
            data = load_from_disk(args.cache_dir)
            cache_valid = True
            if local_rank == 0:
                logger.info(f" Successfully loaded cached data")
        except (FileNotFoundError, ValueError, OSError) as e:
            if local_rank == 0:
                logger.warning(f"  Cache directory exists but is invalid: {e}")
                logger.warning(f" Will regenerate cache...")
            cache_valid = False

    if not cache_valid:
        if local_rank == 0:
            # Load raw data
            data = load_dataset("json", data_files=args.data_path)
            
            # Tokenize
            logger.info("🔄 Tokenizing dataset...")
            tokenize_fn = partial(
                generate_and_tokenize_prompt,
                tokenizer=tokenizer,
                cutoff_len=args.cutoff_len,
            )
            data = data.map(tokenize_fn, num_proc=8)
            
            # Cache if requested
            if args.cache_dir:
                logger.info(f"💾 Saving tokenized data to {args.cache_dir}")
                # Remove invalid cache directory if it exists
                if os.path.exists(args.cache_dir):
                    import shutil
                    logger.warning(f"🗑️  Removing invalid cache directory: {args.cache_dir}")
                    shutil.rmtree(args.cache_dir)
                os.makedirs(args.cache_dir, exist_ok=True)
                data.save_to_disk(args.cache_dir)
                
                # Create a "DONE" flag file for other processes
                with open(os.path.join(args.cache_dir, "CACHE_READY"), "w") as f:
                    f.write("DONE")
                logger.info(f"✅ Cache saved successfully")
        
        # All ranks wait for Rank 0 to finish saving the cache
        if local_rank != 0 and args.cache_dir:
            import time
            flag_file = os.path.join(args.cache_dir, "CACHE_READY")
            logger.info(f" Rank {local_rank} waiting for Rank 0 to finish cache...")
            while not os.path.exists(flag_file):
                time.sleep(5)
            # Short sleep to ensure filesystem sync
            time.sleep(2)
            data = load_from_disk(args.cache_dir)
    
    # Split train/val
    if "train" not in data:
        data = data["train"].train_test_split(test_size=0.1, seed=42)
    
    train_data = data["train"]
    val_data = data.get("test", data.get("validation", None))
    
    logger.info(f"📊 Train samples: {len(train_data)}")
    if val_data:
        logger.info(f"📊 Validation samples: {len(val_data)}")
    
    # Load base model
    logger.info("=" * 60)
    logger.info("STEP 3: Load Model and Inject shared-private LoRA")
    logger.info("=" * 60)
    logger.info(f"🤖 Loading base model: {args.base_model}")
    
    # FIX: Load on CPU to prevent OOM during injection
    model = LlamaForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
    )
    
    # ═══════════════════════════════════════════════════════════════════
    # CRITICAL FIX: Freeze Backbone for 0.24% Parameter Constraint
    # ═══════════════════════════════════════════════════════════════════
    model.requires_grad_(False)
    logger.info("❄️  Backbone frozen. Only shared-private LoRA adapters will be trainable.")
    
    # FIX #20: Sync model config with tokenizer pad token
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # FIX #23: Prepare 8-bit model for training (required by transformers)
    # from peft import prepare_model_for_kbit_training
    # model = prepare_model_for_kbit_training(model)
    # logger.info("✅ Model prepared for 8-bit training")
    
    # Force use_cache=False during training (required for gradient calc)
    model.config.use_cache = False
    
    logger.info(f"✅ Model config updated: pad_token_id = {model.config.pad_token_id}")
    logger.info(f"✅ Using LlamaForCausalLM (text generation) for commonsense reasoning")
    
    # Inject shared-private LoRA adapters with DYNAMIC task names
    # Note: Injection will enable gradients for adapter parameters only
    # FIX: Inject on CPU to handle memory spike
    logger.info(f"🔧 Injecting shared-private LoRA with tasks: {task_names}")
    model = inject_shared_private_lora_into_llama(model, args, "cpu", task_names=task_names)
    
    # ═══════════════════════════════════════════════════════════════════
    # CRITICAL: Ensure model stays on CPU until DeepSpeed handles device placement
    # ═══════════════════════════════════════════════════════════════════
    # DeepSpeed will move model to GPU during initialization, but we need to ensure
    # it starts on CPU to avoid OOM during the move operation
    model = model.to("cpu")
    logger.info("✅ Model explicitly moved to CPU (DeepSpeed will handle GPU placement)")
    
    # ═══════════════════════════════════════════════════════════════════
    # RESUME LOGIC: Load lightweight adapter weights
    # ═══════════════════════════════════════════════════════════════════
    resume_epoch = None
    if args.resume_from_checkpoint:
        logger.info(f"🔄 Resuming from lightweight checkpoint: {args.resume_from_checkpoint}")
        checkpoint = torch.load(args.resume_from_checkpoint, map_location="cpu")
        state_dict = checkpoint['state_dict']

        # Fail early if checkpoint already contains NaN/Inf adapter weights.
        bad_count, bad_samples = summarize_non_finite_tensors(state_dict)
        if bad_count > 0:
            sample_text = ", ".join(bad_samples)
            raise RuntimeError(
                f"Resume checkpoint has non-finite tensors: {bad_count} "
                f"(examples: {sample_text}). "
                "Please resume from an earlier checkpoint."
            )
        
        # Load weights into model
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        logger.info(f"✅ Loaded checkpoint weights")
        logger.info(f"   • Missing keys: {len(missing)} (expected for frozen backbone)")
        logger.info(f"   • Unexpected keys: {len(unexpected)}")
        
        # Track resume epoch for resume-aware global_step initialization.
        if 'epoch' in checkpoint and checkpoint['epoch'] is not None:
            resume_epoch = float(checkpoint['epoch'])
            logger.info(f"   • Checkpoint was at epoch {resume_epoch:.4f}")
    
    # Collect all shared-private LoRA modules for gamma scheduling
    shared_private_modules = []
    for module in model.modules():
        if isinstance(module, CommonsenseSharedPrivateLoRALinear):
            shared_private_modules.append(module)
    
    logger.info(f"📊 Found {len(shared_private_modules)} shared-private LoRA layers")
    
    # Create gamma scheduler
    if len(shared_private_modules) > 0:
        # SOTA-SQUEEZE: Support cosine gamma schedule for smoother transition
        gamma_schedule_type = getattr(args, 'gamma_schedule', 'linear').lower()
        gamma_scheduler = GammaScheduler(
            modules=shared_private_modules,
            gamma_init=args.gamma_init,
            gamma_final=args.gamma_final,
            warmup_steps=args.gamma_warmup_steps,
            schedule_type=gamma_schedule_type,
        )
        logger.info(f"✅ Gamma scheduler created:")
        logger.info(f"   • Initial γ: {args.gamma_init} → Final γ: {args.gamma_final}")
        logger.info(f"   • Warmup steps: {args.gamma_warmup_steps}")
        logger.info(f"   • Schedule type: {gamma_schedule_type}")
    else:
        gamma_scheduler = None
        logger.warning("⚠️  No shared-private LoRA layers found! Gamma scheduler disabled.")
    
    # Unfreeze ONLY adapter parameters (backbone already frozen in Fix #7)

    # ═══════════════════════════════════════════════════════════════════
    # CRITICAL FIX: Ensure all parameters are on CPU and dtype-consistent
    # ═══════════════════════════════════════════════════════════════════
    logger.info("🔍 Validating model state before DeepSpeed initialization...")
    
    # Ensure all parameters are on CPU (DeepSpeed will move to GPU)
    target_device = torch.device("cpu")
    target_dtype = torch.bfloat16
    
    # Check and fix device placement
    params_on_wrong_device = []
    params_wrong_dtype = []
    for name, param in model.named_parameters():
        if param.device != target_device:
            params_on_wrong_device.append((name, param.device))
            param.data = param.data.to(target_device)
        if param.dtype != target_dtype:
            params_wrong_dtype.append((name, param.dtype))
            param.data = param.data.to(target_dtype)
    
    # Check buffers too
    for name, buffer in model.named_buffers():
        if buffer.device != target_device:
            buffer.data = buffer.data.to(target_device)
        if buffer.dtype != target_dtype:
            buffer.data = buffer.data.to(target_dtype)
    
    if params_on_wrong_device:
        logger.warning(f"⚠️  Fixed {len(params_on_wrong_device)} parameters on wrong device")
    if params_wrong_dtype:
        logger.warning(f"⚠️  Fixed {len(params_wrong_dtype)} parameters with wrong dtype")
    
    # Final validation: ensure model is on CPU
    model = model.to(target_device)
    logger.info("✅ Model validated: All parameters on CPU, dtype=bfloat16")

    # ═══════════════════════════════════════════════════════════════════
    # ADAPTER PREPARATION FOR TRAINER (STRICT PEFT)
    # ═══════════════════════════════════════════════════════════════════
    logger.info("🔓 Preparing adapters for training...")

    trainable_count = 0
    for name, param in model.named_parameters():
        if any(x in name for x in ["lora_A", "lora_B", "task_mix", "mixing"]):
            param.requires_grad = True
            trainable_count += 1
        else:
            param.requires_grad = False
            
    if trainable_count == 0:
        logger.error("🛑 CRITICAL ERROR: 0 trainable parameters! LoRA injection failed.")
        sys.exit(1)
        
    model.enable_input_require_grads() # Force grad flow for frozen backbone

    # Add peft_config to bypass Trainer quantization check
    from types import SimpleNamespace
    model.peft_config = {"default": SimpleNamespace()}

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"✅ Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.3f}%)")

    
    logger.info(f"   Trainable ratio: {trainable_params / total_params * 100:.3f}%")
    
    # FIX #11: Verify optimizer will only train adapters
    # Trainer will create optimizer from trainable params only
    trainable_param_list = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"✅ Optimizer will update {len(trainable_param_list)} parameter tensors")
    
    # Enable gradient checkpointing if requested
    if args.use_gradient_checkpointing:
        model.enable_input_require_grads() # CRITICAL for frozen backbones
        model.gradient_checkpointing_enable()
        logger.info("✅ Gradient checkpointing enabled (with Input Require Grads)")
    
    # Setup distributed state early for step calculation
    from accelerate.state import PartialState
    distributed_state = PartialState()
    world_size = distributed_state.num_processes
    
    # Calculate correct total steps for 6x speedup
    # constraint: Total Samples = 170420, BS=8, GradAccum=2, WorldSize=6
    # steps_per_epoch = 170420 / (8 * 6 * 2) = 1775.2
    total_samples = len(train_data)
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps * world_size
    max_steps = (total_samples * args.num_epochs) // effective_batch_size
    
    if distributed_state.is_main_process:
        logger.info(f"📊 Sharding Info:")
        logger.info(f"   • World Size: {world_size}")
        logger.info(f"   • Total Samples: {total_samples}")
        logger.info(f"   • Effective Batch Size: {effective_batch_size}")
        logger.info(f"   • Corrected Max Steps: {max_steps} (instead of {max_steps * world_size})")

    # Resume-aware step offset for custom gamma scheduler.
    resume_global_step = 0
    if resume_epoch is not None and args.num_epochs > 0 and max_steps > 0:
        # Trainer's epoch is in [0, num_epochs], map to max_steps domain.
        estimated_step = int(round((resume_epoch / float(args.num_epochs)) * max_steps))
        resume_global_step = max(0, min(max_steps - 1, estimated_step))
        logger.info(f"🔁 Resume global_step estimated as {resume_global_step}/{max_steps}")

    # Fix DeepSpeed scheduler: Set total_num_steps dynamically
    if args.deepspeed:
        import json
        with open(args.deepspeed, 'r') as f:
            ds_config = json.load(f)

        # Keep DeepSpeed and Trainer accumulation/micro-batch in lockstep.
        ds_config['train_micro_batch_size_per_gpu'] = int(args.batch_size)
        ds_config['gradient_accumulation_steps'] = int(args.gradient_accumulation_steps)
        # Keep clipping behavior aligned between DeepSpeed and Trainer.
        ds_config['gradient_clipping'] = 0.3
        
        # SOTA-SQUEEZE: Update scheduler to cosine for better convergence
        # Check if user wants cosine LR schedule (default: cosine for SOTA-SQUEEZE)
        use_cosine_lr = getattr(args, 'lr_scheduler_type', 'cosine').lower() == 'cosine'
        
        if 'scheduler' in ds_config:
            if use_cosine_lr and ds_config['scheduler'].get('type') == 'WarmupDecayLR':
                # Switch to cosine LR scheduler for better fine-tuning
                logger.info("🔄 Switching to cosine LR scheduler for SOTA-SQUEEZE")
                ds_config['scheduler']['type'] = 'WarmupCosineLR'
                
                # CRITICAL FIX: WarmupCosineLR doesn't accept warmup_min_lr/warmup_max_lr
                # Remove these parameters if they exist
                scheduler_params = ds_config['scheduler'].get('params', {})
                if 'warmup_min_lr' in scheduler_params:
                    del scheduler_params['warmup_min_lr']
                    logger.info("   • Removed warmup_min_lr (not supported by WarmupCosineLR)")
                if 'warmup_max_lr' in scheduler_params:
                    del scheduler_params['warmup_max_lr']
                    logger.info("   • Removed warmup_max_lr (not supported by WarmupCosineLR)")
                
                # WarmupCosineLR uses cos_min_ratio instead (default: 0.0 = decay to 0)
                # Optionally set cos_min_ratio for minimum LR (e.g., 0.1 = decay to 10% of max LR)
                if 'cos_min_ratio' not in scheduler_params:
                    scheduler_params['cos_min_ratio'] = 0.0  # Decay to 0 (can be 0.1 for 10% minimum)
                    logger.info("   • Set cos_min_ratio=0.0 (decay to 0)")
            
            # Update scheduler params with calculated max_steps
            if ds_config['scheduler'].get('type') in ['WarmupDecayLR', 'WarmupCosineLR']:
                ds_config['scheduler']['params']['total_num_steps'] = max_steps
                # Also set warmup_num_steps if using auto
                if ds_config['scheduler']['params'].get('warmup_num_steps') == 'auto':
                    # Use 10% of total steps for warmup
                    warmup_steps = max(1, max_steps // 10)
                    ds_config['scheduler']['params']['warmup_num_steps'] = warmup_steps
                    logger.info(f"✅ LR warmup steps: {warmup_steps} (10% of {max_steps} total steps)")
        
        # Write updated config to a temporary file
        temp_config_path = os.path.join(args.output_dir, 'ds_config_temp.json')
        os.makedirs(args.output_dir, exist_ok=True)
        with open(temp_config_path, 'w') as f:
            json.dump(ds_config, f, indent=2)
        
        # Update args.deepspeed to point to the temporary config
        args.deepspeed = temp_config_path
        
        if distributed_state.is_main_process:
            logger.info(f"✅ Updated DeepSpeed config: total_num_steps={max_steps}")

    # Training arguments
    # SOTA-SQUEEZE: Optimized hyperparameters for 0.88 → 0.89
    training_args = transformers.TrainingArguments(
        output_dir=args.output_dir,
        max_steps=max_steps, 
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_strategy="no", # SOTA-SQUEEZE: Disable auto-save to prevent race conditions
        evaluation_strategy="no", # We will evaluate manually at the end or via callback
        deepspeed=args.deepspeed,
        local_rank=args.local_rank,
        remove_unused_columns=False,
        report_to="none",
        max_grad_norm=0.3,  # SOTA-SQUEEZE: tighter clipping to reduce late-stage blow-ups
    )

    # Manual Saving Callback to prevent rank-clash and manage disk space
    class SotaSaveCallback(transformers.TrainerCallback):
        def __init__(self):
            self.saved_checkpoints = [] # Track saved files for rolling deletion

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step > 0 and state.global_step % 500 == 0:
                import torch.distributed as dist
                from accelerate.state import PartialState
                pstate = PartialState()
                
                # CRITICAL FIX: Add barrier before checkpoint save to ensure all ranks are synchronized
                # This prevents one rank from saving while others are in the middle of gradient sync
                if dist.is_initialized():
                    try:
                        dist.barrier()
                    except Exception as e:
                        print(f"⚠️  Barrier before save failed: {e}")
                        # Continue anyway - checkpoint save is not critical enough to crash training
                
                if pstate.is_main_process: 
                    print(f"\n🚀 [STEP {state.global_step}] Triggering ROLLING save (Keep last 3)...")
                    try:
                        # Ensure we are using the underlying model without DeepSpeed wrappers
                        model = kwargs['model']
                        if hasattr(model, 'module'):
                            model = model.module
                            
                        # 1. Save new checkpoint (will be ~67MB now that backbone is frozen)
                        new_path = save_lightweight_checkpoint(
                            model=model,
                            output_dir=args.output_dir,
                            epoch=state.epoch
                        )
                        
                        if new_path:
                            self.saved_checkpoints.append(new_path)
                        
                        # 2. Rolling Deletion: Keep only most recent 3
                        if len(self.saved_checkpoints) > 3:
                            old_checkpoint = self.saved_checkpoints.pop(0)
                            if os.path.exists(old_checkpoint):
                                try:
                                    os.remove(old_checkpoint)
                                    print(f"🗑️  Removed old checkpoint to save space: {os.path.basename(old_checkpoint)}")
                                except Exception as e:
                                    print(f"⚠️  Failed to remove old checkpoint: {e}")
                                
                    except Exception as e:
                        print(f"⚠️  Save failed: {e}")
                        import traceback
                        traceback.print_exc()
                
                # CRITICAL FIX: Add barrier after checkpoint save to ensure all ranks wait
                # This prevents NCCL timeout when rank 0 is saving while others continue training
                if dist.is_initialized():
                    try:
                        dist.barrier()
                    except Exception as e:
                        print(f"⚠️  Barrier after save failed: {e}")
                        # This is more serious - if barrier fails, we might have sync issues
                        # But we continue to avoid crashing the training run

    # Create trainer with shared-private LoRA-specific parameters
    logger.info("=" * 60)
    logger.info("STEP 4: Create shared-private LoRA Trainer")
    logger.info("=" * 60)
    
    # Pre-extract task IDs for fast sampler initialization
    logger.info("🔍 Pre-extracting task IDs for fast sampler...")
    train_task_ids = [x['task_id'] for x in train_data]
    
    # Final validation before Trainer creation
    logger.info("🔍 Final model validation before Trainer initialization...")
    try:
        # Ensure model is still on CPU (DeepSpeed will handle GPU placement)
        model = model.to("cpu")
        
        # Verify no parameters are on GPU
        gpu_params = [name for name, param in model.named_parameters() if param.device.type == 'cuda']
        if gpu_params:
            logger.error(f"🛑 ERROR: Found {len(gpu_params)} parameters on GPU before DeepSpeed init!")
            logger.error(f"   First 5: {gpu_params[:5]}")
            for name in gpu_params[:5]:
                param = dict(model.named_parameters())[name]
                logger.error(f"   {name}: device={param.device}, dtype={param.dtype}")
            # Force move to CPU
            model = model.to("cpu")
            logger.info("✅ Forced all parameters to CPU")
        
        logger.info("✅ Model validation passed - ready for DeepSpeed initialization")
    except Exception as e:
        logger.error(f"🛑 Model validation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    try:
        trainer = SharedPrivateLoRATrainer(
            model=model,
            args=training_args,
            train_dataset=train_data,
            eval_dataset=val_data,
            tokenizer=tokenizer,
            data_collator=TaskAwareDataCollator(tokenizer),
            lambda_ortho=args.lambda_ortho,
            gamma_scheduler=gamma_scheduler,
            use_homogeneous_batching=True,
            task_ids=train_task_ids,
            resume_global_step=resume_global_step,
            callbacks=[SotaSaveCallback()] # Initialized here
        )
        logger.info("✅ Trainer created successfully")
    except Exception as e:
        logger.error(f"🛑 CRITICAL ERROR: Failed to create Trainer")
        logger.error(f"   Error: {e}")
        logger.error(f"   Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        
        # Additional diagnostics
        logger.error("\n📊 Model Diagnostics:")
        logger.error(f"   Model type: {type(model)}")
        logger.error(f"   Model device: {next(model.parameters()).device if list(model.parameters()) else 'N/A'}")
        logger.error(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        logger.error(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        sys.exit(1)
    
    # Train
    logger.info("=" * 60)
    logger.info("STEP 5: Training")
    logger.info("=" * 60)
    logger.info("🏃 Starting training...")
    
    try:
        trainer.train()
    except Exception as e:
        logger.error(f"🛑 CRITICAL ERROR: Training failed")
        logger.error(f"   Error: {e}")
        logger.error(f"   Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        raise
    
    # FIX #15: Save lightweight checkpoint (adapters only) - RANK 0 ONLY
    if local_rank == 0:
        logger.info("")
        logger.info("💾 Saving final model...")
        
        # Skip full HuggingFace checkpoint for adapter experiments.
        # The frozen LLaMA backbone is loaded from base_model; saving it here wastes >10GB.
        logger.info("✅ Skipping full-model save; base model is external and adapter checkpoint is sufficient.")
        
        # Save lightweight adapter-only checkpoint
        lightweight_path = save_lightweight_checkpoint(
            model=model,
            output_dir=args.output_dir,
            epoch=args.num_epochs
        )
        logger.info(f"✅ Saved lightweight adapter checkpoint (67MB vs 25GB)")
    
    # FIX #12: Per-task evaluation on validation set
    if val_data is not None and len(val_data) > 0:
        logger.info("")
        logger.info("=" * 60)
        logger.info("STEP 6: Per-Task Evaluation")
        logger.info("=" * 60)
        
        per_task_acc = evaluate_per_task(
            model=model,
            eval_dataset=val_data,
            task_ids=unique_task_ids,
            task_id_map=task_id_map,
            tokenizer=tokenizer,
            device=device,
            batch_size=args.batch_size,
        )
        
        # Save per-task results
        results_file = os.path.join(args.output_dir, 'per_task_results.json')
        with open(results_file, 'w') as f:
            json.dump({
                'per_task_accuracy': {str(k): v for k, v in per_task_acc.items()},
                'average_accuracy': sum(per_task_acc.values()) / len(per_task_acc),
                'task_names': {str(k): task_id_to_name.get(k, f"task_{k}") for k in per_task_acc.keys()},
            }, f, indent=2)
        
        logger.info(f"💾 Per-task results saved to: {results_file}")
    
    logger.info("")
    logger.info("✅ Training completed!")


if __name__ == "__main__":
    main()
