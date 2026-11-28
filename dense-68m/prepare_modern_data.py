"""Train our own BPE and write CPU memory-mapped foundation/SFT corpora."""

import collections
import hashlib
import itertools
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "8")
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from dialogue_data import ROOT, SPECIAL, normalize
from modern_tokenizer import ModernTokenizer

SOURCE = ROOT / "data/modern-source"
DESTINATION = ROOT / "data/dialogue-v2"
CONTEXT = 1024
COUNTS = collections.Counter()
IDENTITY = re.compile(r"jingyaogong|MiniMind|我是.{0,18}(?:通义千问|ChatGPT)|由.{0,16}(?:OpenAI|阿里巴巴|百度|腾讯).{0,12}(?:训练|开发)", re.I)
THINK = re.compile(r"<think>.*?</think>", re.S)
EVAL_CASES = json.loads((ROOT / "dialogue_v2_cases.json").read_text(encoding="utf-8")) + json.loads((ROOT / "dialogue_cases.json").read_text(encoding="utf-8"))
EXCLUDED = {normalize(m["content"]) for case in EVAL_CASES for m in case["messages"] if m["role"] == "user"}
EXCLUDED_PATTERN = re.compile("|".join(re.escape(item) for item in sorted(EXCLUDED, key=len, reverse=True) if len(item) >= 9))


def group(text):
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big") % 100


def foundation_records():
    with (SOURCE / "pretrain_t2t_mini.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            text = normalize(THINK.sub("", json.loads(line)["text"]))
            if len(text) < 40 or IDENTITY.search(text) or EXCLUDED_PATTERN.search(text):
                continue
            yield text


def conversation_records():
    with (SOURCE / "sft_t2t_mini.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            messages = []
            valid = True
            for item in row.get("conversations", row.get("messages", [])):
                role = item.get("role")
                text = normalize(THINK.sub("", str(item.get("content", ""))))
                if role not in ("user", "assistant") or not text or item.get("tool_calls"):
                    valid = False
                    break
                if IDENTITY.search(text) or (role == "user" and text in EXCLUDED):
                    valid = False
                    break
                if role != ("user" if len(messages) % 2 == 0 else "assistant"):
                    valid = False
                    break
                messages.append({"role": role, "content": text})
            if valid and len(messages) >= 2 and len(messages) % 2 == 0:
                yield messages


def curriculum_records(count=30000):
    # Small, explicitly labelled, programmatically verified practice tasks. None
    # of the frozen evaluation templates or reserved entity combinations is used.
    rng = random.Random(20261023)
    names = ["小明", "小红", "小刚", "小兰", "小文", "小宇", "小静", "小安"]
    cities = ["成都", "武汉", "长沙", "合肥", "苏州", "西安", "天津", "深圳", "济南", "郑州"]
    colors = ["红色", "绿色", "蓝色", "黄色", "白色", "黑色"]
    for i in range(count):
        kind = i % 6
        if kind == 0:
            name, city = rng.choice(names), rng.choice(cities)
            yield [{"role": "user", "content": f"大家好，我是{name}，我居住的城市是{city}。"},
                   {"role": "assistant", "content": f"你好，{name}。"},
                   {"role": "user", "content": rng.choice(["我居住在哪个城市？", "请告诉我，我的居住地是哪里？", "我之前告诉你我住在哪儿？"])},
                   {"role": "assistant", "content": rng.choice([city + "。", f"你住在{city}。"])}]
        elif kind == 1:
            color = rng.choice(colors)
            yield [{"role": "user", "content": f"请记下：我喜欢的颜色为{color}。"},
                   {"role": "assistant", "content": "好的。"},
                   {"role": "user", "content": "请说出我喜欢的颜色。"},
                   {"role": "assistant", "content": f"你喜欢{color}。"}]
        elif kind == 2:
            word = rng.choice(["谢谢", "明白", "早上好", "再见", "欢迎", "苹果", "学习", "和平", "星空"])
            yield [{"role": "user", "content": rng.choice([f"直接抄写这段文字，除此之外什么也不写：{word}", f"你的回答必须恰好是“{word}”，不能加别的字。"])},
                   {"role": "assistant", "content": word}]
        elif kind == 3:
            number = "".join(rng.choices("0123456789", k=4))
            yield [{"role": "user", "content": f"记住编号{number}。"},
                   {"role": "assistant", "content": "我会参考这个编号。"},
                   {"role": "user", "content": "刚才的编号是多少？"},
                   {"role": "assistant", "content": number}]
        elif kind == 4:
            a, b = rng.randrange(30), rng.randrange(30)
            yield [{"role": "user", "content": rng.choice([f"计算{a}+{b}，仅给出得数。", f"如果原有{a}个球，又添了{b}个，总数是多少？"])},
                   {"role": "assistant", "content": str(a + b)}]
        else:
            first, second = rng.sample(colors, 2)
            yield [{"role": "user", "content": f"盒子里有{first}的笔，书包里有{second}的笔。"},
                   {"role": "assistant", "content": "知道了。"},
                   {"role": "user", "content": "书包里的笔是哪种颜色？"},
                   {"role": "assistant", "content": second + "。"}]


def fit_tokenizer():
    engine = Tokenizer(models.BPE(unk_token="<unk>"))
    engine.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    engine.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=7680, min_frequency=3, special_tokens=SPECIAL,
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)

    def texts():
        number = 0
        for text in foundation_records():
            if group(text) != 0:
                yield text
                number += 1
                if number >= 40000:
                    break
        for messages in itertools.islice(conversation_records(), 12000):
            if group(messages[0]["content"]) != 0:
                for message in messages:
                    yield message["content"]

    print("Fitting our own BPE on training records only...", flush=True)
    engine.train_from_iterator(texts(), trainer=trainer)
    engine.save(str(DESTINATION / "tokenizer.json"))
    print(f"Tokenizer ready: {engine.get_vocab_size()} tokens", flush=True)
    return ModernTokenizer((DESTINATION / "tokenizer.json").read_text(encoding="utf-8"))


def prepare_foundation(tokenizer):
    files = {name: (DESTINATION / f"foundation-{name}.bin").open("wb", buffering=8*1024*1024)
             for name in ("train", "validation")}
    lengths, texts = [], []

    def flush():
        if not texts:
            return
        encoded = tokenizer.engine.encode_batch(texts, add_special_tokens=False)
        for text, tokens in zip(texts, encoded):
            split = "validation" if group(text) == 0 else "train"
            ids = [tokenizer.bos] + tokens.ids + [tokenizer.eot]
            files[split].write(np.asarray(ids, dtype=np.uint16).tobytes())
            COUNTS[f"foundation_{split}_documents"] += 1
            COUNTS[f"foundation_{split}_tokens"] += len(ids)
            if split == "validation" and len(lengths) < 1000:
                lengths.append((len(text), len(tokens.ids)))
        texts.clear()

    for text in foundation_records():
        # Escaping these extremely rare literal strings avoids manufacturing roles.
        if any(item in text for item in SPECIAL):
            text = text.replace("<", "〈").replace(">", "〉")
        texts.append(text)
        if len(texts) == 256:
            flush()
            count = COUNTS["foundation_train_documents"] + COUNTS["foundation_validation_documents"]
            if count % 51200 == 0:
                print(f"Foundation documents: {count:,}", flush=True)
    flush()
    for handle in files.values():
        handle.close()
    COUNTS["bpe_validation_characters_per_token"] = sum(a for a, _ in lengths) / sum(b for _, b in lengths)


def prepare_sft(tokenizer):
    writers = {name: (DESTINATION / f"sft-{name}.bin").open("wb", buffering=8*1024*1024)
               for name in ("train", "validation", "curriculum")}
    indices = {name: [] for name in writers}
    offsets = {name: 0 for name in writers}
    seen = set()

    def append(messages, split):
        # Serialize each turn once. Build a recent full-turn window for each answer.
        serialized = []
        for message in messages:
            content = tokenizer.encode(message["content"])
            role = tokenizer.user if message["role"] == "user" else tokenizer.assistant
            serialized.append([role] + content + [tokenizer.eot])
        for end in range(2, len(messages) + 1, 2):
            answer_length = len(serialized[end - 1]) - 1
            pair_length = 1 + len(serialized[end - 2]) + len(serialized[end - 1])
            if answer_length > 512 or pair_length > CONTEXT + 1:
                COUNTS["sft_overlong_complete_pair_skipped"] += 1
                continue
            key_text = (json.dumps(messages[:end], ensure_ascii=False) if split == "curriculum" else
                        messages[end-2]["content"] + "\0" + messages[end-1]["content"])
            key = hashlib.sha256(key_text.encode("utf-8")).digest()
            if key in seen:
                COUNTS["sft_exact_duplicate_pair_skipped"] += 1
                continue
            seen.add(key)
            start, length = end - 2, pair_length
            while start >= 2 and length + len(serialized[start-2]) + len(serialized[start-1]) <= CONTEXT + 1:
                start -= 2
                length += len(serialized[start]) + len(serialized[start+1])
            ids = [tokenizer.bos] + list(itertools.chain.from_iterable(serialized[start:end]))
            loss_start = len(ids) - answer_length
            indices[split].append((offsets[split], len(ids), loss_start))
            writers[split].write(np.asarray(ids, dtype=np.uint16).tobytes())
            offsets[split] += len(ids)
            COUNTS[f"sft_{split}_examples"] += 1
            COUNTS[f"sft_{split}_assistant_tokens"] += answer_length
            COUNTS[f"sft_{split}_multiturn_examples"] += int(end - start > 2)

    # Training first, then validation: exact cross-split final pairs are removed.
    for wanted in ("train", "validation"):
        for i, messages in enumerate(conversation_records()):
            split = "validation" if group(messages[0]["content"]) == 0 else "train"
            if split == wanted:
                append(messages, split)
            if i and i % 100000 == 0:
                print(f"SFT {wanted}: scanned {i:,} conversations", flush=True)
    for messages in curriculum_records():
        if any(m["content"] in EXCLUDED for m in messages if m["role"] == "user"):
            raise ValueError("Curriculum accidentally contains a frozen evaluation prompt.")
        append(messages, "curriculum")
    for name, handle in writers.items():
        handle.close()
        np.save(DESTINATION / f"sft-{name}-index.npy", np.asarray(indices[name], dtype=np.int64))


def main():
    if (DESTINATION / "preparation-report.json").exists():
        raise ValueError("The prepared dataset already exists.")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    tokenizer = fit_tokenizer() if not (DESTINATION / "tokenizer.json").exists() else ModernTokenizer.from_file(DESTINATION / "tokenizer.json")
    prepare_foundation(tokenizer)
    prepare_sft(tokenizer)
    fingerprints = {}
    for path in sorted(DESTINATION.glob("*")):
        if path.is_file():
            with path.open("rb") as handle:
                fingerprints[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {"statistics": dict(COUNTS), "context_length": CONTEXT,
              "tokenizer": "locally_fitted_byte_level_BPE_7680",
              "normalization": "NFKC_and_OpenCC_t2s", "dtype": "uint16_cpu_memory_map",
              "source": json.loads((SOURCE / "source.json").read_text(encoding="utf-8")),
              "fingerprints": fingerprints,
              "evaluation_cases_sha256": hashlib.sha256((ROOT / "dialogue_v2_cases.json").read_bytes()).hexdigest(),
              "split_note": "1% source-record/initial-question hash split; exact final SFT pairs deduplicated, no claim of semantic cross-source decontamination.",
              "curriculum_note": "Explicit procedural practice data, mixed only during SFT; frozen prompts excluded. Inference has no answer rules.",
              "reasoning_content_used": False, "pretrained_weights_downloaded": False}
    (DESTINATION / "preparation-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["statistics"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
