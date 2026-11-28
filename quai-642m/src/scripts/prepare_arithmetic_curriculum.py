"""Program-verified arithmetic; split complete fact families before augmentation."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import random

SYSTEM = "你是一个计算助手。按要求只输出整数结果。"
CATEGORIES = ("add_no_carry", "add_carry", "sub_no_borrow", "sub_borrow")


def family(a, b, operator):
    # a+b=c and c-a=b/c-b=a share a family, including swapped addends.
    x, y, total = (a, b, a + b) if operator == "+" else (b, a - b, a)
    return (min(x, y), max(x, y), total)


def problem(a, b, operator):
    answer = a + b if operator == "+" else a - b
    category = ("add_carry" if a % 10 + b % 10 >= 10 else "add_no_carry") if operator == "+" else (
        "sub_borrow" if a % 10 < b % 10 else "sub_no_borrow")
    return {"a": a, "b": b, "operator": operator, "answer": answer, "category": category}


def prompt(p, style):
    a, b, op = p["a"], p["b"], p["operator"]
    if style == 0:
        return f"计算：{a}{op}{b}。只输出整数。"
    if style == 1:
        return f"{a}{'加上' if op == '+' else '减去'}{b}等于多少？只写整数。"
    if style == 2:
        return f"请算{a}与{b}的{'和' if op == '+' else '差'}，只给整数结果。"
    if style == 3:
        return (f"把{a}和{b}合在一起，一共是多少？只写一个整数。" if op == "+" else
                f"从{a}中拿走{b}，还剩多少？只写一个整数。")
    return f"两个数依次是{a}、{b}，求{'总和' if op == '+' else '前数减后数'}。不写过程。"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


def prepare(output, train_families=512, dev_families=128, test_families=100, variants=3, seed=42, holdout_facts=()):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to overwrite a prepared corpus")
    if min(train_families, dev_families, test_families) < 1 or not 1 <= variants <= 3:
        raise ValueError("Positive family counts and one to three variants are required")
    rng = random.Random(seed)
    protected = set()
    for path in holdout_facts:
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            op = item.get("operator", item.get("op"))
            if op not in {"+", "-"} or "a" not in item or "b" not in item:
                raise ValueError("Holdout facts require a,b and op/operator; refusing a partial protection")
            protected.add(family(int(item["a"]), int(item["b"]), op))
    held_numbers = set(rng.sample(list(range(10, 100)), 18))
    families = defaultdict(list)
    for a, b in itertools.product(range(10, 100), repeat=2):
        for op in ("+", "-"):
            if op == "-" and a < b:
                continue
            families[family(a, b, op)].append(problem(a, b, op))
    pools = defaultdict(dict)
    for key, equations in families.items():
        if key in protected:
            continue
        if held_numbers.intersection(key):
            eligible = [p for p in equations if p["a"] in held_numbers or p["b"] in held_numbers]
            if eligible:
                pools["new_numbers"][key] = eligible
            continue
        value = int(fingerprint([seed, key])[:12], 16) / 16**12
        split = "train" if value < .70 else "dev" if value < .85 else "test"
        pools[split][key] = equations

    def choose(pool, count):
        candidates = {}
        for category in CATEGORIES:
            candidates[category] = [(key, p) for key, eqs in pool.items() for p in eqs if p["category"] == category]
            rng.shuffle(candidates[category])
        selected, used = [], set()
        for i in range(count):
            category = CATEGORIES[i % 4]
            while candidates[category] and candidates[category][-1][0] in used:
                candidates[category].pop()
            if not candidates[category]:
                raise ValueError(f"Insufficient disjoint families for {category}; reduce requested count")
            key, p = candidates[category].pop()
            selected.append((key, p)); used.add(key)
        return selected

    selected = {"train": choose(pools["train"], train_families),
                "dev": choose(pools["dev"], dev_families),
                "test": choose(pools["test"], test_families),
                "new_numbers": choose(pools["new_numbers"], test_families)}
    for left, right in itertools.combinations(selected, 2):
        assert {k for k, _ in selected[left]}.isdisjoint(k for k, _ in selected[right])
    training = []
    for key, representative in selected["train"]:
        options = [(p, style) for p in pools["train"][key] for style in range(3)
                   if (p, style) != (representative, 0)]
        rng.shuffle(options)
        chosen = [(representative, 0)] + options[:variants - 1]
        for p, style in chosen:
            # Every target is recomputed from operands, never generated by a teacher LLM.
            assert p["answer"] == (p["a"] + p["b"] if p["operator"] == "+" else p["a"] - p["b"])
            training.append({"group_id": fingerprint(key), "category": p["category"],
                "arithmetic_fact": p, "conversations": [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt(p, style)},
                    {"role": "assistant", "content": str(p["answer"])}]})
    rng.shuffle(training)

    def episodes(items, section, style):
        return [{"id": f"{section}-{i:04d}", "group_id": fingerprint(key), "category": p["category"],
                 "section": section, "system": SYSTEM,
                 "turns": [{"user": prompt(p, style if style < 3 else 3 + i % 2),
                            "verifier": {"type": "number", "answer": p["answer"]}}]}
                for i, (key, p) in enumerate(items)]
    dev = episodes(selected["dev"], "development", 0)
    test = []
    for key in ["test", "new_numbers"]:
        test += episodes(selected[key], key + "_familiar", 0)
        test += episodes(selected[key], key + "_new_wording", 3)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "train.jsonl", training)
    write_jsonl(output / "development.jsonl", dev)
    write_jsonl(output / "final.jsonl", test)
    manifest = {"generator_version": 1, "seed": seed, "reference": "exact Python integer arithmetic",
        "scope": "two operands 10..99; addition and nonnegative subtraction",
        "heldout_values": sorted(held_numbers),
        "heldout_definition": "No held value occurs anywhere in a training/dev arithmetic fact, including its result; digit characters are shared.",
        "family_definition": "sorted addends and sum; inverses and commuted expressions stay in one split",
        "split_family_counts": {k: len(v) for k, v in selected.items()},
        "cross_split_family_disjoint": True, "train_presentations": len(training),
        "train_unique_equations": len({(r['arithmetic_fact']['a'], r['arithmetic_fact']['b'], r['arithmetic_fact']['operator']) for r in training}),
        "train_categories": dict(Counter(r["category"] for r in training)),
        "final_unique_equations": 2 * test_families, "final_prompts": len(test),
        "paired_final_wording": True, "training_styles": [0, 1, 2], "heldout_styles": [3, 4],
        "protected_prior_fact_families": len(protected),
        "protected_files": {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in holdout_facts},
        "files": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                  for name in ("train.jsonl", "development.jsonl", "final.jsonl")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-families", type=int, default=512)
    parser.add_argument("--dev-families", type=int, default=128)
    parser.add_argument("--test-families", type=int, default=100)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-facts", type=Path, action="append", default=[])
    a = parser.parse_args()
    print(json.dumps(prepare(a.output, a.train_families, a.dev_families, a.test_families, a.variants, a.seed, a.holdout_facts), ensure_ascii=False, indent=2))
