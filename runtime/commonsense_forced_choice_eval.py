#!/usr/bin/env python3
"""Shared forced-choice commonsense evaluator for official MTL-LoRA and v34B shared-private LoRA."""
import argparse, ast, json, os, re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, LlamaTokenizer

from src.custom_model import LlamaForCausalLM
from src.utils import wrap_model
import torch.nn as nn
from shared_private_commonsense import CommonsenseSharedPrivateLoRALinear

TASKS = ["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande", "ARC-Challenge", "ARC-Easy", "openbookqa"]
TASK_TO_ID = {name: i for i, name in enumerate(TASKS)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", choices=["official_mlora", "shared_private_lora"], required=True)
    p.add_argument("--base_model", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset_path", required=True)
    p.add_argument("--output_file", required=True)
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--limit", type=int, default=0, help="0 means full dataset")
    p.add_argument("--cutoff_len", type=int, default=512)
    p.add_argument("--lora_target_modules", type=ast.literal_eval, default='["q_proj", "k_proj", "v_proj", "o_proj"]')
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lambda_num", type=int, default=8)
    p.add_argument("--num_B", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--shared_r", type=int, default=5)
    p.add_argument("--private_residual_scale", type=float, default=1.0,
                   help="Override gamma for v34B shared-private LoRA modules after loading a checkpoint.")
    p.add_argument("--zero_task_residual", action="store_true",
                   help="Zero task_lora A/B tensors after loading a v34B checkpoint; cross-check for gamma=0 ablation.")
    p.add_argument("--dump_predictions_file", default="",
                   help="Optional JSONL path with every forced-choice prediction and candidate score.")
    p.add_argument("--disable_candidate_batching", action="store_true",
                   help="Debug fallback: score candidates one forward at a time instead of one batched forward per row.")
    return p.parse_args()


def answer_format(task: str) -> str:
    return {
        "boolq": "true/false",
        "piqa": "solution1/solution2",
        "winogrande": "option1/option2",
        "hellaswag": "ending1/ending2/ending3/ending4",
        "social_i_qa": "answer1/answer2/answer3",
    }.get(task, "answer1/answer2/answer3/answer4/answer5")


def generate_prompt(instruction: str, input_text: str = "") -> str:
    if input_text:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

                ### Instruction:
                {instruction}
                
                ### Input:
                {input_text}
                
                ### Response:
                """
    return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

                ### Instruction:
                {instruction}
                
                ### Response:
                """


def candidates_for_task(task: str) -> List[str]:
    if task == "boolq": return ["true", "false"]
    if task == "piqa": return ["solution1", "solution2"]
    if task == "winogrande": return ["option1", "option2"]
    if task == "hellaswag": return ["ending1", "ending2", "ending3", "ending4"]
    if task == "social_i_qa": return ["answer1", "answer2", "answer3"]
    return ["answer1", "answer2", "answer3", "answer4", "answer5"]


def normalize_answer(task: str, text: Any) -> str:
    if isinstance(text, bool):
        return "true" if text else "false"
    s = str(text).strip().lower()
    if task == "boolq":
        if re.search(r"\b(true|yes|1)\b", s): return "true"
        if re.search(r"\b(false|no|0)\b", s): return "false"
        return ""
    if task == "piqa":
        m = re.search(r"\b(solution|option)\s*([12])\b", s) or re.search(r"\b([12])\b", s)
        return f"solution{m.group(m.lastindex)}" if m else ""
    if task == "winogrande":
        m = re.search(r"\b(option)\s*([12])\b", s) or re.search(r"\b([12])\b", s)
        return f"option{m.group(m.lastindex)}" if m else ""
    if task == "hellaswag":
        m = re.search(r"\b(ending|answer|option)\s*([1-4])\b", s) or re.search(r"\b([1-4])\b", s)
        return f"ending{m.group(m.lastindex)}" if m else ""
    m = re.search(r"\b(answer|option)\s*([1-5])\b", s) or re.search(r"\b([1-5])\b", s)
    return f"answer{m.group(m.lastindex)}" if m else ""


def format_dataset_item(task: str, item: Dict[str, Any]) -> Optional[Dict[str, str]]:
    if "instruction" in item and ("answer" in item or "output" in item):
        ans = item.get("answer", item.get("output", ""))
        return {"instruction": str(item.get("instruction", "")), "input": str(item.get("input", "")), "answer": normalize_answer(task, ans)}
    if "original" in item and isinstance(item["original"], dict):
        return format_dataset_item(task, item["original"])
    fmt = answer_format(task)
    if task == "boolq" and "question" in item:
        inst = f"Please answer the following question with true or false, question: {item['question']}\n\nAnswer format: {fmt}"
        return {"instruction": inst, "input": str(item.get("passage", "")), "answer": normalize_answer(task, item.get("answer"))}
    if task == "piqa" and all(k in item for k in ["goal", "sol1", "sol2", "label"]):
        inst = f"Please choose the better solution for the goal.\n\nGoal: {item['goal']}\n\nAnswer format: {fmt}"
        inp = f"solution1: {item['sol1']}\nsolution2: {item['sol2']}"
        return {"instruction": inst, "input": inp, "answer": normalize_answer(task, int(item["label"]) + 1)}
    if task == "social_i_qa" and all(k in item for k in ["context", "question", "answerA", "answerB", "answerC", "label"]):
        inst = f"Please answer the social commonsense question.\n\nContext: {item['context']}\nQuestion: {item['question']}\n\nAnswer format: {fmt}"
        inp = f"answer1: {item['answerA']}\nanswer2: {item['answerB']}\nanswer3: {item['answerC']}"
        return {"instruction": inst, "input": inp, "answer": normalize_answer(task, item["label"])}
    if task == "hellaswag" and all(k in item for k in ["ctx", "endings", "label"]):
        inst = f"Please choose the most plausible ending for the context.\n\nContext: {item['ctx']}\n\nAnswer format: {fmt}"
        inp = "\n".join(f"ending{i+1}: {x}" for i, x in enumerate(item["endings"]))
        return {"instruction": inst, "input": inp, "answer": normalize_answer(task, int(item["label"]) + 1)}
    if task == "winogrande" and all(k in item for k in ["sentence", "option1", "option2", "answer"]):
        inst = f"Please choose the correct option to fill the blank.\n\nSentence: {item['sentence']}\n\nAnswer format: {fmt}"
        inp = f"option1: {item['option1']}\noption2: {item['option2']}"
        return {"instruction": inst, "input": inp, "answer": normalize_answer(task, item["answer"])}
    if task in {"ARC-Challenge", "ARC-Easy"} and all(k in item for k in ["question", "choices", "answerKey"]):
        labels, texts = item["choices"].get("label", []), item["choices"].get("text", [])
        inst = f"Please answer the science multiple choice question.\n\nQuestion: {item['question']}\n\nAnswer format: {fmt}"
        inp = "\n".join(f"answer{i+1}: {txt}" for i, txt in enumerate(texts))
        label_to_idx = {str(lbl).upper(): i + 1 for i, lbl in enumerate(labels)}
        return {"instruction": inst, "input": inp, "answer": normalize_answer(task, label_to_idx.get(str(item["answerKey"]).upper(), item["answerKey"]))}
    if task == "openbookqa" and all(k in item for k in ["question_stem", "choices", "answerKey"]):
        labels, texts = item["choices"].get("label", []), item["choices"].get("text", [])
        inst = f"Please answer the open book multiple choice question.\n\nQuestion: {item['question_stem']}\n\nAnswer format: {fmt}"
        inp = "\n".join(f"answer{i+1}: {txt}" for i, txt in enumerate(texts))
        label_to_idx = {str(lbl).upper(): i + 1 for i, lbl in enumerate(labels)}
        return {"instruction": inst, "input": inp, "answer": normalize_answer(task, label_to_idx.get(str(item["answerKey"]).upper(), item["answerKey"]))}
    return None


def load_data(root: str, task: str, limit: int) -> List[Dict[str, str]]:
    raw = json.load(open(os.path.join(root, task, "test.json")))
    if limit and limit > 0: raw = raw[:limit]
    rows = [x for x in (format_dataset_item(task, item) for item in raw) if x is not None]
    if not rows: raise RuntimeError(f"no valid rows for {task}")
    return rows



def inject_shared_private_lora(model, args, device):
    target_modules = set(args.lora_target_modules)
    for name, module in list(model.named_modules()):
        if not any(name.endswith(t) for t in target_modules) or not isinstance(module, nn.Linear):
            continue
        parent = model
        parts = name.split('.')
        for part in parts[:-1]:
            parent = getattr(parent, part)
        attr = parts[-1]
        original = getattr(parent, attr)
        view = SimpleNamespace(
            in_features=original.in_features,
            out_features=original.out_features,
            weight=original.weight,
            bias=original.bias,
            r=args.lora_r,
        )
        wrapped = CommonsenseSharedPrivateLoRALinear(
            original_lora_layer=view,
            device=device,
            gamma=1.0,
            shared_rank=args.shared_r,
            shared_alpha=args.lora_alpha,
            shared_dropout=args.lora_dropout,
            enable_mixing=True,
            tasks=TASKS,
            task_alpha=args.lora_alpha,
            bmix_experts=2,
            bmix_temperature=0.5,
        )
        setattr(parent, attr, wrapped)


def set_task_for_model_v34b(model, task):
    for module in model.modules():
        if isinstance(module, CommonsenseSharedPrivateLoRALinear):
            module.set_task(task)


def configure_v34b_residual_ablation(model, gamma: float, zero_task_residual: bool = False):
    count = 0
    zeroed = 0
    for module in model.modules():
        if not isinstance(module, CommonsenseSharedPrivateLoRALinear):
            continue
        module.set_gamma(float(gamma))
        count += 1
        if zero_task_residual:
            for task_layer in module.task_lora.values():
                with torch.no_grad():
                    if hasattr(task_layer, "lora_A"):
                        task_layer.lora_A.zero_()
                        zeroed += 1
                    if hasattr(task_layer, "lora_B"):
                        task_layer.lora_B.zero_()
                        zeroed += 1
    if count:
        print(f"[Ablation] Set v34B shared-private LoRA gamma={float(gamma):.4f} on {count} modules; zero_task_residual={zero_task_residual}, zeroed_tensors={zeroed}")


def load_model(args):
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    tokenizer = LlamaTokenizer.from_pretrained(args.base_model) if "llama" in args.base_model.lower() else AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.padding_side = "left"; tokenizer.pad_token_id = tokenizer.eos_token_id
    if args.adapter == "official_mlora":
        model = LlamaForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map={"": local_rank} if torch.cuda.is_available() else None, trust_remote_code=True)
        config = {"type": "mlora", "r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout, "lambda_num": args.lambda_num, "B_num": args.num_B, "B_scale": args.temperature, "diagonal_format": False}
        model = wrap_model(model, args.lora_target_modules, config)
        state = {k.replace("module.", ""): v for k, v in torch.load(args.checkpoint, map_location="cpu").items()}
        msg = model.load_state_dict(state, strict=False)
        if msg.unexpected_keys: raise RuntimeError(f"unexpected official keys: {msg.unexpected_keys[:10]}")
        model.eval(); return tokenizer, model, device
    model = LlamaForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.requires_grad_(False)
    inject_shared_private_lora(model, args, torch.device("cpu"))
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected: raise RuntimeError(f"unexpected v34b keys: {unexpected[:10]}")
    configure_v34b_residual_ablation(model, args.private_residual_scale, args.zero_task_residual)
    model.to(device); model.eval(); return tokenizer, model, device


def candidate_nll(model, tokenizer, args, task: str, item: Dict[str, str], answer_text: str, style: str) -> Tuple[float, int]:
    device = next(model.parameters()).device
    prompt = generate_prompt(item["instruction"], item.get("input", ""))
    response = ("the correct answer is " + answer_text) if style == "phrase" else answer_text
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    enc = tokenizer(prompt + response, return_tensors="pt", truncation=True, max_length=args.cutoff_len, add_special_tokens=False)
    input_ids, attention_mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    labels = input_ids.clone(); labels[:, : min(len(prompt_ids), labels.shape[1])] = -100
    with torch.no_grad():
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}
        if args.adapter == "official_mlora": kwargs["lambda_index"] = torch.tensor([TASK_TO_ID[task]], dtype=torch.long, device=device)
        logits = model(**kwargs).logits
    shift_logits, shift_labels = logits[:, :-1, :].float(), labels[:, 1:]
    valid = shift_labels.ne(-100)
    if valid.sum().item() == 0: return float("inf"), 0
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), ignore_index=-100, reduction="none").reshape_as(shift_labels)
    return loss[valid].mean().item(), int(valid.sum().item())


def candidate_nll_batch(model, tokenizer, args, task: str, item: Dict[str, str], answer_texts: List[str], style: str) -> List[Tuple[str, float, int]]:
    """Score all forced-choice candidates for one row in a single forward pass.

    This preserves the original metric: mean NLL over answer tokens only.
    We right-pad manually because generation is not used and right padding keeps
    the prompt prefix at the same label positions for every candidate.
    """
    device = next(model.parameters()).device
    prompt = generate_prompt(item["instruction"], item.get("input", ""))
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    prompt_len = len(prompt_ids)
    encoded: List[Tuple[str, List[int]]] = []
    max_len = 0
    for answer_text in answer_texts:
        response = ("the correct answer is " + answer_text) if style == "phrase" else answer_text
        ids = tokenizer(
            prompt + response,
            truncation=True,
            max_length=args.cutoff_len,
            add_special_tokens=False,
        )["input_ids"]
        encoded.append((answer_text, ids))
        max_len = max(max_len, len(ids))

    if max_len == 0:
        return [(answer_text, float("inf"), 0) for answer_text, _ in encoded]

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    input_ids = torch.full((len(encoded), max_len), int(pad_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(encoded), max_len), dtype=torch.long, device=device)
    labels = torch.full((len(encoded), max_len), -100, dtype=torch.long, device=device)
    for i, (_, ids) in enumerate(encoded):
        if not ids:
            continue
        seq = torch.tensor(ids, dtype=torch.long, device=device)
        seq_len = seq.numel()
        input_ids[i, :seq_len] = seq
        attention_mask[i, :seq_len] = 1
        labels[i, :seq_len] = seq
        labels[i, : min(prompt_len, seq_len)] = -100

    with torch.no_grad():
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}
        if args.adapter == "official_mlora":
            kwargs["lambda_index"] = torch.full((len(encoded),), TASK_TO_ID[task], dtype=torch.long, device=device)
        logits = model(**kwargs).logits

    shift_logits, shift_labels = logits[:, :-1, :].float(), labels[:, 1:]
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(shift_labels)

    out: List[Tuple[str, float, int]] = []
    for i, (answer_text, _) in enumerate(encoded):
        valid = shift_labels[i].ne(-100)
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            out.append((answer_text, float("inf"), 0))
        else:
            out.append((answer_text, loss[i][valid].mean().item(), valid_count))
    return out


def main():
    args = parse_args()
    tokenizer, model, _ = load_model(args)
    all_results = []
    dump_fh = None
    if args.dump_predictions_file:
        os.makedirs(os.path.dirname(args.dump_predictions_file), exist_ok=True)
        dump_fh = open(args.dump_predictions_file, "w")
    for task in args.tasks:
        if args.adapter == "shared_private_lora":
            set_task_for_model_v34b(model, task)
        rows, cands = load_data(args.dataset_path, task, args.limit), candidates_for_task(task)
        task_result = {"task": task, "n": len(rows), "candidates": cands}
        for style in ["phrase", "bare"]:
            correct, examples, ranks = 0, [], []
            pred_hist = {cand: 0 for cand in cands}
            gold_hist = {cand: 0 for cand in cands}
            for row_idx, item in enumerate(tqdm(rows, desc=f"{args.adapter}:{task}:{style}")):
                if args.disable_candidate_batching:
                    scores = [(cand, *candidate_nll(model, tokenizer, args, task, item, cand, style)) for cand in cands]
                else:
                    scores = candidate_nll_batch(model, tokenizer, args, task, item, cands, style)
                scores_sorted = sorted(scores, key=lambda x: x[1])
                pred, gold = scores_sorted[0][0], normalize_answer(task, item["answer"])
                correct += int(pred == gold)
                pred_hist[pred] = pred_hist.get(pred, 0) + 1
                gold_hist[gold] = gold_hist.get(gold, 0) + 1
                ordered = [x[0] for x in scores_sorted]
                gold_rank = ordered.index(gold) + 1 if gold in ordered else None
                ranks.append(gold_rank)
                margin = None
                if len(scores_sorted) > 1:
                    margin = scores_sorted[1][1] - scores_sorted[0][1]
                if len(examples) < 3:
                    examples.append({"gold": gold, "pred": pred, "scores": scores_sorted[:5], "gold_rank": gold_rank, "margin": margin})
                if dump_fh is not None:
                    dump_fh.write(json.dumps({
                        "adapter": args.adapter,
                        "checkpoint": args.checkpoint,
                        "dataset_path": args.dataset_path,
                        "task": task,
                        "style": style,
                        "row_idx": row_idx,
                        "gold": gold,
                        "pred": pred,
                        "correct": pred == gold,
                        "gold_rank": gold_rank,
                        "margin": margin,
                        "scores": [
                            {"candidate": cand, "nll": float(nll), "valid_tokens": int(valid)}
                            for cand, nll, valid in scores_sorted
                        ],
                        "instruction": item.get("instruction", "")[:1000],
                        "input": item.get("input", "")[:1000],
                    }) + "\n")
            valid_ranks = [r for r in ranks if r is not None]
            task_result[f"forced_choice_{style}"] = {
                "accuracy": correct / len(rows),
                "correct": correct,
                "total": len(rows),
                "mean_gold_rank": sum(valid_ranks) / max(len(valid_ranks), 1),
                "pred_hist": pred_hist,
                "gold_hist": gold_hist,
                "examples": examples,
            }
        all_results.append(task_result)
    if dump_fh is not None:
        dump_fh.close()
    summary = {"adapter": args.adapter, "checkpoint": args.checkpoint, "dataset_path": args.dataset_path, "limit": args.limit, "results": all_results, "macro_forced_choice_phrase": sum(x["forced_choice_phrase"]["accuracy"] for x in all_results) / len(all_results), "macro_forced_choice_bare": sum(x["forced_choice_bare"]["accuracy"] for x in all_results) / len(all_results)}
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w") as f: json.dump(summary, f, indent=2)
    print(json.dumps({"adapter": args.adapter, "macro_forced_choice_phrase": summary["macro_forced_choice_phrase"], "macro_forced_choice_bare": summary["macro_forced_choice_bare"], "tasks": [{"task": x["task"], "phrase": x["forced_choice_phrase"]["accuracy"], "bare": x["forced_choice_bare"]["accuracy"], "n": x["n"]} for x in all_results]}, indent=2))

if __name__ == "__main__": main()
