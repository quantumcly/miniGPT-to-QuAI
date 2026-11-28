"""Compare actual generated answers on the frozen 60-case diagnostic set."""

import argparse
import collections
import json
from pathlib import Path

import torch

from dialogue_data import ROOT, normalize
from modern_inference import generate_reply, load_bundle


def screen(text, rule):
    if rule["kind"] == "exact":
        expected = rule["answers"][0]
        if expected.startswith("{"):
            try:
                return json.loads(text) == json.loads(expected)
            except (ValueError, TypeError):
                return False
        return text.strip() == expected
    answer = normalize(text)
    return any(normalize(item) in answer for item in rule["answers"]) and not any(
        normalize(item) in answer for item in rule.get("forbidden", []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, tokenizer, metadata = load_bundle(args.checkpoint)
    cases = json.loads((Path(__file__).resolve().parent / "dialogue_v2_cases.json").read_text(encoding="utf-8"))
    records, lines = [], []
    for temperature in (0., .7):
        for case in cases:
            generated = generate_reply(model, tokenizer, case["messages"], 96, temperature, 123)
            item = {**case, "temperature": temperature, **generated,
                    "automatic_screen_hit": screen(generated["text"], case["automatic_screen"])}
            records.append(item)
            lines.extend([f"[{case['id']}; temperature={temperature}]",
                          *[f"{m['role']}: {m['content']}" for m in case["messages"]],
                          "assistant: " + generated["text"], "stop: " + generated["stop_reason"], ""])
            print(f"{case['id']} {temperature}: {generated['text'][:160]}", flush=True)
    episodes = [
        ["你好，你能做些什么？", "我叫何钧，在厦门生活。", "你还记得我住在哪里吗？", "我刚才告诉你我叫什么？"],
        ["我今天做实验失败了，有点灰心。", "我已经试了两次。你能给我一个简短建议吗？"],
        ["水为什么受热会变成水蒸气？", "那冰变成水叫什么？"],
        ["请只回复“明白”。", "把“早安”重复三次，用逗号分隔。"],
    ]
    dialogues = []
    for episode in episodes:
        history = []
        for turn, question in enumerate(episode):
            history.append({"role": "user", "content": question})
            result = generate_reply(model, tokenizer, history, 128, .7, 456 + turn)
            history.append({"role": "assistant", "content": result["text"] or ""})
            if not result["text"]:
                break
        dialogues.append(history)
    summary = {}
    for temperature in (0., .7):
        categories = {}
        for category in ("knowledge", "instruction", "memory"):
            items = [item for item in records if item["temperature"] == temperature and item["category"] == category]
            categories[category] = {"hits": sum(item["automatic_screen_hit"] for item in items), "total": len(items)}
        pairs = collections.defaultdict(list)
        for item in records:
            if item["temperature"] == temperature and item["category"] == "memory":
                pairs[item["pair_id"]].append(item)
        categories["memory_both_counterfactuals"] = {"hits": sum(all(item["automatic_screen_hit"] for item in items) for items in pairs.values()), "total": len(pairs)}
        summary[str(temperature)] = categories
    report = {**metadata, "checkpoint": str(args.checkpoint.resolve()), "samples": records,
              "automatic_screen": summary, "multi_turn_episodes": dialogues,
              "note": "Keyword hits are screening aids, not factual correctness. Inspect full answers for contradictions and hallucinations. Exact output tasks use literal output or JSON equivalence. Models have different tokenizers; generation limits are 96 model tokens."}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "samples.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "samples.txt").write_text("\n".join(lines), encoding="utf-8")
    (args.output_dir / "episodes.json").write_text(json.dumps(dialogues, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
