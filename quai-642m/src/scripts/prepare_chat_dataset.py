"""Audit/deduplicate SFT or teacher text, exclude held-out tasks, split by group.

Teacher verification uses separately supplied trusted task answers, never a
teacher-generated correctness label. No API requests or tokenizer alignment.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from dataset.dialogue import encode_conversation, normalize_messages
from trainer.chat_rewards import read_episodes, verify
from trainer.chat_training import tokenizer_fingerprint


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).split())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def question_keys(row):
    users = ([t['user'] for t in row['turns']] if 'turns' in row else
             [m['content'] for m in row['conversations'] if m['role'] == 'user'])
    return {fingerprint([normalized(x) for x in users[:i]]) for i in range(1, len(users) + 1)}


def repeated_fraction(tokens, n=4):
    if len(tokens) < 24:
        return 0.
    grams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    return 1 - len(set(grams)) / len(grams)


def records(path):
    with open(path, encoding='utf-8') as stream:
        for line, text in enumerate(stream, 1):
            if text.strip():
                yield line, json.loads(text)


def file_hash(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def curate(inputs, output, tokenizer, holdouts=(), tasks_path=None, max_length=1024,
           max_reasoning_tokens=256, max_repeat=.6, require_verified=False,
           validation_fraction=.1, seed=42):
    if not 0 <= validation_fraction < 1 or not 0 <= max_repeat <= 1:
        raise ValueError('Invalid split/repetition limit')
    if max_length < 1 or max_reasoning_tokens < 0:
        raise ValueError('Invalid token limits')
    tasks = {}
    if tasks_path:
        for row in read_episodes(tasks_path):
            if not row.get('id') or row['id'] in tasks:
                raise ValueError('Trusted tasks need unique nonempty ids')
            tasks[row['id']] = row
    if require_verified and not tasks:
        raise ValueError('--require-verified needs a separate --tasks file')
    held_keys, held_groups = set(), set()
    for path in holdouts:
        for _, row in records(path):
            held_keys |= question_keys(row)
            held_groups.update(str(row[k]) for k in ('id', 'task_id', 'group_id') if row.get(k))
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be empty; refusing to overwrite a curated dataset')
    output.mkdir(parents=True, exist_ok=True)
    counts, seen_questions, seen_dialogues = Counter(), set(), set()
    handles = {name: (output / f'{name}.jsonl').open('w', encoding='utf-8')
               for name in ('train', 'validation', 'rejected')}
    try:
        for path in inputs:
            for line, row in records(path):
                counts['input'] += 1
                reason, verified_count = None, 0
                try:
                    messages = normalize_messages(row['conversations'])
                    ids, _ = encode_conversation(tokenizer, messages, max_length)
                    users = [m['content'] for m in messages if m['role'] == 'user']
                    answers = [m for m in messages if m['role'] == 'assistant']
                    key = fingerprint([normalized(x) for x in users])
                    dialogue_key = fingerprint(messages)
                    group = str(row.get('group_id') or row.get('task_id') or key)
                    identities = {str(row[k]) for k in ('id', 'task_id', 'group_id') if row.get(k)}
                    if question_keys(row) & held_keys or identities & held_groups or group in held_groups:
                        reason = 'heldout_overlap'
                    elif key in seen_questions or dialogue_key in seen_dialogues:
                        reason = 'duplicate_prompt'
                    for answer in answers:
                        content = answer['content']
                        reasoning = answer.get('reasoning_content') or ''
                        if not reasoning and '<think>' in content:
                            match = re.search(r'<think>(.*?)</think>', content, re.S)
                            if not match:
                                reason = reason or 'unfinished_reasoning'
                            else:
                                reasoning = match.group(1)
                        if len(tokenizer(reasoning, add_special_tokens=False).input_ids) > max_reasoning_tokens:
                            reason = reason or 'reasoning_too_long'
                        text_ids = tokenizer(reasoning + '\n' + content, add_special_tokens=False).input_ids
                        if repeated_fraction(text_ids) > max_repeat:
                            reason = reason or 'repetition'
                    task = tasks.get(row.get('task_id'))
                    if task is not None:
                        expected_users = [turn['user'] for turn in task['turns']]
                        system = messages[0]['content'] if messages[0]['role'] == 'system' else ''
                        if (users != expected_users or len(answers) != len(task['turns']) or
                            system != task.get('system', '') or any(m['role'] == 'tool' for m in messages)):
                            reason = reason or 'task_context_mismatch'
                        else:
                            for answer, turn in zip(answers, task['turns']):
                                text = answer['content']
                                if answer.get('reasoning_content'):
                                    text = '<think>' + answer['reasoning_content'] + '</think>' + text
                                verified_count += int(verify(text, turn['verifier']) == 1)
                            if verified_count != len(answers):
                                reason = reason or 'wrong_teacher_answer'
                    elif require_verified:
                        reason = reason or 'missing_trusted_task'
                except (KeyError, ValueError, TypeError, OverflowError) as exc:
                    reason = f'invalid_sample:{type(exc).__name__}'
                if reason:
                    counts[reason] += 1
                    handles['rejected'].write(json.dumps({'source': str(path), 'line': line, 'reason': reason}) + '\n')
                    continue
                seen_questions.add(key)
                seen_dialogues.add(dialogue_key)
                fraction = int(fingerprint([seed, group])[:16], 16) / 2**64
                split = 'validation' if fraction < validation_fraction else 'train'
                item = {'conversations': messages, 'group_id': group,
                        'provenance': {'source': str(Path(path).resolve()), 'line': line,
                                       'verified_answers': verified_count, 'task_id': row.get('task_id')}}
                for field in ('task_id', 'category'):
                    if field in row:
                        item[field] = row[field]
                handles[split].write(json.dumps(item, ensure_ascii=False) + '\n')
                counts[split] += 1
                counts['accepted_tokens'] += len(ids)
                counts['verified_examples'] += int(verified_count == len(answers))
    finally:
        for handle in handles.values():
            handle.close()
    report = {'counts': dict(counts), 'tokenizer_sha256': tokenizer_fingerprint(tokenizer),
              'sources': {str(p): file_hash(p) for p in inputs},
              'holdouts': {str(p): file_hash(p) for p in holdouts},
              'tasks_sha256': file_hash(tasks_path) if tasks_path else None,
              'settings': {'max_length': max_length, 'max_reasoning_tokens': max_reasoning_tokens,
                           'max_repeat': max_repeat, 'require_verified': require_verified,
                           'validation_fraction': validation_fraction, 'seed': seed}}
    (output / 'manifest.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    if not counts['train']:
        raise ValueError('No training examples survived; inspect manifest.json and rejected.jsonl')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--holdout', nargs='*', default=[])
    parser.add_argument('--tasks')
    parser.add_argument('--require-verified', action='store_true')
    parser.add_argument('--tokenizer', default=str(ROOT / 'model'))
    parser.add_argument('--max-length', type=int, default=1024)
    parser.add_argument('--max-reasoning-tokens', type=int, default=256)
    parser.add_argument('--max-repeat', type=float, default=.6)
    parser.add_argument('--validation-fraction', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report = curate(args.input, args.output, tokenizer, args.holdout, args.tasks,
                    args.max_length, args.max_reasoning_tokens, args.max_repeat,
                    args.require_verified, args.validation_fraction, args.seed)
    print(json.dumps(report['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
