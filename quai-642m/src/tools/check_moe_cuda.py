# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Explicit disposable CUDA/CPU-AdamW checks for the 642M random MoE."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import datasets  # Windows import order.
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.model_quai import QuAIConfig, QuAIForCausalLM
from trainer.chat_training import autocast_for, save_policy, tokenizer_fingerprint
from trainer.cpu_adamw import CPUAdamW
from trainer.moe_upgrade import parameter_report, routing_statistics


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest_state(values):
    result = hashlib.sha256()
    for name, value in values.items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2026102802)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(4); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'model', local_files_only=True)
    config = QuAIConfig(**json.loads(args.config.read_text(encoding='utf-8')))
    assert config.use_moe and config.num_experts == 8 and config.num_experts_per_tok == 2
    model = QuAIForCausalLM(config)
    architecture = parameter_report(model)
    assert architecture['total_parameters'] == 642038080
    # This checkpoint is random, not an upcycled or pretrained source.
    initial = args.output / 'random-initial'
    save_policy(model, tokenizer, initial, 'random_initialization_untrained')
    initial_sha = hashlib.sha256((initial / 'model.pth').read_bytes()).hexdigest()
    model.model.activation_checkpointing = True
    model.to('cuda').train()
    optimizer = CPUAdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    body = tokenizer('小学数学包括整数、小数、分数、乘除法、单位换算、面积和应用题。总价等于单价乘数量。', add_special_tokens=False)['input_ids']
    results = []
    def step(length, number):
        ids = torch.tensor([[tokenizer.bos_token_id] + (body * (length // len(body) + 1))[:length - 2] + [tokenizer.eos_token_id]], device='cuda')
        labels = ids.clone(); labels[:, 0] = -100
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with autocast_for('cuda', 'bfloat16'):
            output = model(ids, labels=labels, attention_mask=ids.ne(tokenizer.pad_token_id))
            loss = output.loss + output.aux_loss
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        router_norms = [float(layer.mlp.gate.weight.grad.norm()) for layer in model.model.layers]
        optimizer.step(); torch.cuda.synchronize()
        states = list(optimizer.state.values())
        finite = all(torch.isfinite(value).all().item() for state in states for key, value in state.items() if key != 'step')
        if not finite: raise RuntimeError('Nonfinite optimizer state')
        row = {'engineering_update': number, 'sequence_length': length, 'loss': float(loss.detach()),
               'cross_entropy': float(output.loss.detach()), 'router_aux_loss': float(output.aux_loss.detach()),
               'gradient_norm': float(norm), 'router_gradient_norms': router_norms,
               'seconds_including_cpu_optimizer': time.perf_counter() - started,
               'effective_tokens': length - 1, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
               'routing': routing_statistics(model), 'optimizer_parameters_with_state': len(states),
               'optimizer_moments_cpu_fp32_finite': finite and all(v.device.type == 'cpu' and v.dtype == torch.float32 for s in states for k, v in s.items() if k != 'step'),
               'updated': True}
        results.append(row)
        write(args.output / 'progress.json', row)
        print(json.dumps(row), flush=True)
    step(256, 1)
    step(512, 2)
    optimizer.zero_grad(set_to_none=True)
    exported = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model_digest = digest_state(exported)
    rng_cpu, rng_cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    checkpoint = args.output / 'engineering-training.pt'
    torch.save({'model': exported, 'optimizer': optimizer.state_dict(), 'torch_rng': rng_cpu,
                'cuda_rng': rng_cuda, 'engineering_cursor': 2, 'config': config.to_dict()}, checkpoint)
    del exported
    optimizer.state.clear(); gc.collect()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    assert digest_state(state['model']) == model_digest
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
    assert state['engineering_cursor'] == 2 and torch.equal(torch.get_rng_state(), rng_cpu)
    assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), rng_cuda))
    del state
    step(512, 3)
    assert all(row['updated'] and row['optimizer_moments_cpu_fp32_finite'] for row in results)
    assert all(norm > 0 for row in results for norm in row['router_gradient_norms'])
    report = {'status': 'passed', 'architecture': architecture, 'initialization': 'random_from_scratch',
              'seed': args.seed, 'old_or_external_weights_loaded': False, 'initial_weight': str(initial / 'model.pth'),
              'initial_sha256': initial_sha, 'discarded_engineering_updates': 3, 'formal_updates': 0,
              'checkpoint_restored_model_digest': model_digest, 'strict_state_restore': True,
              'fp32_cpu_optimizer_restored': True, 'rng_and_cursor_restored': True,
              'fa4_subsequent_trajectory_bitwise_determinism_claimed': False,
              'tokenizer_sha256': tokenizer_fingerprint(tokenizer), 'gpu': torch.cuda.get_device_name(),
              'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'steps': results,
              'peak_allocated_mib': max(row['peak_allocated_mib'] for row in results),
              'fixture_is_not_a_model_capability_evaluation': True}
    write(args.output / 'result.json', report)
    print(json.dumps({'status': 'passed', 'peak_allocated_mib': report['peak_allocated_mib']}), flush=True)


if __name__ == '__main__':
    main()
