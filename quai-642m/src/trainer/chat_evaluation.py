"""Budgeted evaluation; candidate selection never receives gold answers."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import torch

from trainer.chat_rewards import final_answer
from trainer.chat_training import rollout_episode, tokenizer_fingerprint


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def peak_memory(device):
    return torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else None


def select_consensus(candidates):
    """Vote over the entire answer tuple, preserving a coherent trajectory."""
    keys = []
    for candidate in candidates:
        answers = tuple(final_answer(t['text']) for t in candidate['traces'])
        valid = (not candidate['overflow'] and bool(answers) and all(a is not None for a in answers)
                 and all(t['terminated'] for t in candidate['traces']))
        keys.append(answers if valid else None)
    counts = Counter(key for key in keys if key is not None)
    if not counts:
        return 0
    # Ties use sampling order, never correctness, reward, length, or private verifier data.
    winner = max(counts, key=counts.get)
    return keys.index(winner)


@torch.no_grad()
def validation_loss(model, dataset, device, context_factory, max_samples=64):
    was_training = model.training
    model.eval()
    total, count = 0., 0
    try:
        for i in range(min(len(dataset), max_samples)):
            ids, labels = dataset[i]
            length = int((labels != -100).nonzero()[-1]) + 1
            ids, labels = ids[:length].unsqueeze(0).to(device), labels[:length].unsqueeze(0).to(device)
            tokens = int((labels[:, 1:] != -100).sum())
            with context_factory():
                loss = model(ids, labels=labels).loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite validation loss')
            total += float(loss) * tokens
            count += tokens
    finally:
        model.train(was_training)
    return total / count


def evaluate(model, tokenizer, episodes, directory, device, context_factory,
             max_length=1024, max_new_tokens=128, thinking=False, candidates=1,
             limit=0, manifest=None):
    if candidates < 1:
        raise ValueError('eval candidates must be positive')
    output, results = Path(directory), []
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'eval.jsonl').exists() or (output / 'summary.json').exists():
        raise ValueError('Evaluation outputs already exist')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    episode_ids = []
    for i, episode in enumerate(episodes):
        synchronize(device)
        start = time.perf_counter()
        with context_factory():
            group = [rollout_episode(model, tokenizer, episode, max_length,
                                     max_new_tokens, thinking, greedy=candidates == 1) for _ in range(candidates)]
        synchronize(device)
        elapsed = time.perf_counter() - start
        selected_index = select_consensus(group)
        result = group[selected_index]
        episode_id = episode.get('id', i)
        episode_ids.append(episode_id)
        row = {'id': episode_id, 'category': episode.get('category', 'unspecified'),
               'section': episode.get('section', 'unspecified'),
               'reward': result['reward'], 'turn_rewards': result['turn_rewards'],
               'overflow': result['overflow'], 'selected_index': selected_index,
               'answers': [t['text'] for t in result['traces']],
               'terminated': [t['terminated'] for t in result['traces']],
               'all_turns_correct': all(r == 1 for r in result['turn_rewards']),
               'oracle_any_success': any(all(r == 1 for r in c['turn_rewards']) for c in group),
               'seconds': elapsed,
               'generated_tokens': sum(len(t['response']) for c in group for t in c['traces']),
               'candidate_rewards': [c['reward'] for c in group]}
        results.append(row)
        with (output / 'eval.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        if limit and len(results) >= limit:
            break
    by_category, by_section = defaultdict(list), defaultdict(list)
    for row in results:
        by_category[row['category']].append(row)
        by_section[row['section']].append(row)
    elapsed = sorted(r['seconds'] for r in results)
    report = {'episodes': len(results),
              'mean_turn_accuracy': sum(x['reward'] for x in results) / len(results),
              'all_turns_correct': sum(x['all_turns_correct'] for x in results) / len(results),
              'oracle_any_success': sum(x['oracle_any_success'] for x in results) / len(results),
              'overflow_episodes': sum(x['overflow'] for x in results),
              'mean_seconds': sum(elapsed) / len(elapsed),
              'p95_seconds': elapsed[math.ceil(.95 * len(elapsed)) - 1],
              'generated_tokens': sum(x['generated_tokens'] for x in results),
              'cuda_peak_allocated_mib': peak_memory(device),
              'by_category': {name: {'episodes': len(rows), 'accuracy': sum(r['reward'] for r in rows) / len(rows)}
                              for name, rows in by_category.items()},
              'by_section': {name: {'episodes': len(rows), 'accuracy': sum(r['reward'] for r in rows) / len(rows)}
                             for name, rows in by_section.items()},
              'protocol': {'version': 3, 'tokenizer_sha256': tokenizer_fingerprint(tokenizer),
                           'max_length': max_length, 'max_new_tokens': max_new_tokens,
                           'thinking': thinking, 'candidates': candidates,
                           'decoder': 'greedy' if candidates == 1 else 'full_distribution_temperature_1',
                           'selection': 'answer_tuple_consensus', 'episode_ids': episode_ids},
              'manifest': manifest or {}}
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def compare_reports(baseline, candidate, max_accuracy_drop=0.):
    if not math.isfinite(max_accuracy_drop) or not 0 <= max_accuracy_drop <= 1:
        raise ValueError('Invalid regression tolerance')
    if baseline['protocol'] != candidate['protocol']:
        raise ValueError('Evaluation protocols/sample ids differ; not a controlled comparison')
    for key in ('data_sha256', 'seed'):
        if key not in baseline['manifest'] or key not in candidate['manifest'] or baseline['manifest'][key] != candidate['manifest'][key]:
            raise ValueError(f'Evaluation {key} differs')
    delta = candidate['mean_turn_accuracy'] - baseline['mean_turn_accuracy']
    whole_delta = candidate['all_turns_correct'] - baseline['all_turns_correct']
    categories = {name: candidate['by_category'][name]['accuracy'] - values['accuracy']
                  for name, values in baseline['by_category'].items()}
    if set(baseline.get('by_section', {})) != set(candidate.get('by_section', {})):
        raise ValueError('Evaluation sections differ')
    sections = {name: candidate['by_section'][name]['accuracy'] - values['accuracy']
                for name, values in baseline.get('by_section', {}).items()}
    same_runtime = all(baseline['manifest'].get(key) == candidate['manifest'].get(key)
                       for key in ('device', 'precision', 'torch', 'hardware', 'attention_backend', 'deterministic'))
    return {'accuracy_delta': delta,
            'all_turns_delta': whole_delta, 'category_deltas': categories, 'section_deltas': sections,
            'mean_seconds_delta': candidate['mean_seconds'] - baseline['mean_seconds'] if same_runtime else None,
            'passed': all(value >= -max_accuracy_drop for value in [delta, whole_delta, *categories.values(), *sections.values()])}
