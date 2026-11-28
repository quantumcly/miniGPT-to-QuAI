"""Locked raw-text foundation evaluation, with no gold answers in prompts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import datasets
import torch
from transformers import AutoTokenizer
from dataset.pretrain_corpus import TokenCorpus, file_hash
from trainer.chat_training import load_policy, tokenizer_fingerprint, autocast_for, sample_answer
from trainer.pretrain_engine import evaluate_loss, atomic_json


def score_completion(text, answer, terminated):
    full = re.fullmatch(r"\s*([+-]?\d+)\s*[。.!]?\s*", text)
    prefix = re.match(r"\s*([+-]?\d+)(?!\d)", text)
    if prefix and re.match(r"[.,]\d", text[prefix.end():]): prefix = None
    return {"strict_answer_correct": bool(full and int(full.group(1)) == answer and terminated),
            "numeric_prefix_correct": bool(prefix and int(prefix.group(1)) == answer),
            "has_extra_text": bool(prefix and text[prefix.end():].strip(" \n\t。.!"))}


def main(args):
    if args.output.exists() and any(args.output.iterdir()): raise ValueError("Evaluation already exists")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(42); torch.use_deterministic_algorithms(False)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
    model, _ = load_policy(args.init, tokenizer)
    model.config.attention_backend = args.attention_backend
    for layer in model.model.layers: layer.self_attn.backend = args.attention_backend
    model.to("cuda").eval()
    context = lambda: autocast_for("cuda", "bfloat16")
    final = TokenCorpus(args.corpus / "final", tokenizer_fingerprint(tokenizer))
    development = TokenCorpus(args.corpus / "development", tokenizer_fingerprint(tokenizer))
    losses = {"development": evaluate_loss(model, development, torch.device("cuda"), context, 8, tokenizer.pad_token_id),
              "final": evaluate_loss(model, final, torch.device("cuda"), context, 8, tokenizer.pad_token_id)}
    generation = [json.loads(s) for s in (args.corpus / "final-generation.jsonl").read_text(encoding="utf-8").splitlines()]
    answers, by_section = [], defaultdict(list)
    for item in generation:
        # Only the public prompt is encoded. item['answer'] is used afterwards.
        prompt = [tokenizer.bos_token_id] + tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
        tick = time.perf_counter()
        with torch.no_grad(), context():
            tokens = sample_answer(model, prompt, tokenizer.eos_token_id, 32, greedy=True)
        terminated = bool(tokens) and tokens[-1] == tokenizer.eos_token_id
        text = tokenizer.decode(tokens[:-1] if terminated else tokens, skip_special_tokens=False)
        scores = score_completion(text, item["answer"], terminated) if "answer" in item else {"strict_answer_correct": None}
        correct = scores["strict_answer_correct"]
        row = {**item, "completion": text, "tokens": tokens, "terminated": terminated,
               **scores, "seconds": time.perf_counter() - tick}
        answers.append(row)
        if correct is not None: by_section[item["section"]].append(correct)
        with (args.output / "answers.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    math = [r for r in answers if r["strict_answer_correct"] is not None]
    summary = {"status": "completed", "weight": str(args.init), "weight_sha256": file_hash(args.init),
               "losses": losses, "math_correct": sum(r["strict_answer_correct"] for r in math),
               "math_cases": len(math), "math_full_answer_accuracy": sum(r["strict_answer_correct"] for r in math) / len(math),
               "math_numeric_prefix_accuracy": sum(r["numeric_prefix_correct"] for r in math) / len(math),
               "math_correct_prefix_with_extra_text": sum(r["numeric_prefix_correct"] and r["has_extra_text"] for r in math),
               "by_section": {k: {"correct": sum(v), "cases": len(v)} for k, v in by_section.items()},
               "free_continuations": len(answers) - len(math),
               "protocol": {"mode": "raw_prefix_without_chat_template", "decoder": "greedy", "max_new_tokens": 32,
                            "precision": "bfloat16", "attention_backend": args.attention_backend,
                            "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
                            "generation_sha256": file_hash(args.corpus / "final-generation.jsonl"),
                            "final_manifest_sha256": file_hash(args.corpus / "final/manifest.json"),
                            "gold_answers_in_model_prompts": False},
               "limitation": "Local foundation diagnostic, not general chat ability or an official benchmark. Exact family isolation only."}
    atomic_json(args.output / "summary.json", summary)
    final.close(); development.close()
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--attention-backend", choices=["cudnn", "fa4", "math"], default="fa4")
    main(p.parse_args())
