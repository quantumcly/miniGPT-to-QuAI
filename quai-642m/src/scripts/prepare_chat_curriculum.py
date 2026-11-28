"""Create a small, deterministic learning curriculum, not a general chat corpus.

Train/eval use disjoint identifiers and numeric ranges. Real post-training also
needs curated natural conversations; these tasks exercise the implementation.
"""
import argparse
import json
import random
from pathlib import Path


def build_episode(index, split, rng):
    tag = f"{split}-{index:05d}-{rng.randrange(10000, 99999)}"
    low, high = (1, 40) if split == "train" else (41, 80)
    x, y = rng.randrange(low, high), rng.randrange(low, high)
    z = x + 3
    if index % 2 == 0:
        turns = [
            {"user": f"请记住我的代号是 {tag}。只回复这个代号。", "verifier": {"type": "exact", "answer": tag}},
            {"user": f"插一个算术问题：{x}+{y} 等于多少？只回复数字。", "verifier": {"type": "number", "answer": x+y}},
            {"user": "最初告诉你的代号是什么？只回复代号。", "verifier": {"type": "exact", "answer": tag}},
        ]
        reasoning = [f"用户指定的代号是 {tag}。", f"计算 {x}+{y}={x+y}。", f"最初的代号是 {tag}，中间没有更改。"]
    else:
        turns = [
            {"user": f"设 x={x}, y={y}。以后只用数字回答。x+y 是多少？", "verifier": {"type": "number", "answer": x+y}},
            {"user": f"更正：x 改成 {z}，y 不变。现在 x+y 是多少？", "verifier": {"type": "number", "answer": z+y}},
            {"user": "继续使用更正后的值，x-y 是多少？", "verifier": {"type": "number", "answer": z-y}},
        ]
        reasoning = [f"初始 x={x}, y={y}，相加为 {x+y}。", f"只更新 x={z}，保留 y={y}，相加为 {z+y}。", f"当前 x={z}, y={y}，相减为 {z-y}。"]
    system = "你是一个对话助手。跟踪用户提供的事实和后续更正。遵守每一轮对最终答案的格式要求。"
    category = 'memory' if index % 2 == 0 else 'state_update'
    episode = {"id": tag, "category": category, "system": system, "turns": turns}
    cold, sft = [{"role": "system", "content": system}], [{"role": "system", "content": system}]
    for turn, reason in zip(turns, reasoning):
        user = {"role": "user", "content": turn["user"]}
        answer = {"role": "assistant", "content": str(turn["verifier"]["answer"])}
        cold.extend([user, {**answer, "reasoning_content": reason}])
        sft.extend([user, answer])
    metadata = {'task_id': tag, 'group_id': tag, 'category': category}
    return episode, {"conversations": cold, **metadata}, {"conversations": sft, **metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-count', type=int, default=256)
    parser.add_argument('--eval-count', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.train_count, args.eval_count) < 1:
        parser.error('counts must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output must be empty; refusing to overwrite existing datasets')
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for split, count in [('train', args.train_count), ('eval', args.eval_count)]:
        rows = [build_episode(i, split, rng) for i in range(count)]
        files = {f'{split}_episodes.jsonl': [r[0] for r in rows]}
        if split == 'train':
            files.update({'coldstart.jsonl': [r[1] for r in rows], 'sft.jsonl': [r[2] for r in rows]})
        for name, content in files.items():
            (args.output / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in content), encoding='utf-8')
    print(f'Wrote curriculum to {args.output}. This is a pipeline exercise, not a general chat dataset.')


if __name__ == '__main__':
    main()
