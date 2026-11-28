"""Strict semantic identity, explicit legacy import, portable runtime profiles."""
import copy
import json
import platform
import time
import numpy as np
import torch
from trainer.portable_optimizer import validate_canonical

FORMAT = 'raw_pretrain_portable_fp32_v1'


def semantic_contract(settings):
    cfg = copy.deepcopy(settings['model_config'])
    cfg.pop('attention_backend', None)
    # Execution paths, kernel, moment placement, microbatch partition and software
    # patch versions may change. Architecture/data/order/update/LR semantics may not.
    keys = ('random_init', 'tokenizer_fingerprint', 'init_sha256',
            'initial_parameter_sha256', 'corpus', 'validation', 'precision',
            'epochs', 'seed', 'bucket_size', 'learning_rate', 'warmup_fraction',
            'minimum_lr_ratio', 'weight_decay', 'grad_clip', 'router_load_guard')
    contract = {key: copy.deepcopy(settings[key]) for key in keys}
    contract.update(model_config=cfg,
                    chunks_per_update=settings['batch_size'] * settings['accumulation_steps'],
                    total_target_tokens=settings['corpus']['target_tokens'] * settings['epochs'])
    return contract


def runtime_record(settings):
    keys = ('device', 'attention_backend', 'activation_checkpointing',
            'micro_token_budget', 'optimizer', 'batch_size', 'accumulation_steps',
            'torch_version', 'numpy_version', 'deterministic')
    return {'epoch': time.time(), 'platform': platform.platform(),
            'python': platform.python_version(),
            **{key: settings[key] for key in keys}}


def validate_resume(state, settings, corpus, trusted_legacy=None):
    if state.get('format') == 'raw_pretrain_fp32_v1':
        if trusted_legacy is None or state['settings']['source_sha256'] != trusted_legacy:
            raise ValueError('Legacy source identity differs or explicit import is missing')
    elif state.get('format') == FORMAT:
        if trusted_legacy is not None:
            raise ValueError('Portable checkpoint is not a legacy checkpoint')
        if state['settings']['source_sha256'] != settings['source_sha256']:
            raise ValueError('Portable source contract differs')
        if state.get('portable_contract') != semantic_contract(settings):
            raise ValueError('Portable semantic contract differs')
    else:
        raise ValueError('Unsupported complete checkpoint format')
    if semantic_contract(state['settings']) != semantic_contract(settings):
        raise ValueError('Architecture/data/init/order/update/LR contract differs')
    # Use the same ordering implementation and NumPy release when continuing a
    # partially visited epoch. CUDA wheels may differ within the same torch release.
    if state['settings']['torch_version'].split('+')[0] != settings['torch_version'].split('+')[0]:
        raise ValueError('PyTorch base release differs')
    if state['settings']['numpy_version'] != settings['numpy_version']:
        raise ValueError('NumPy version differs; data ordering is frozen')
    validate_canonical(state['optimizer'])
    if type(state['step']) is not int or state['step'] < 0:
        raise ValueError('Invalid update counter')
    for value in state['model'].values():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError('Require finite complete FP32 model state')
    epoch, cursor = state['epoch'], state['cursor']
    if not 0 <= epoch < settings['epochs'] or not 0 <= cursor <= len(corpus):
        raise ValueError('Data position outside frozen epoch')
    order = corpus.order(settings['seed'], epoch, settings['bucket_size'])
    visited = state['visited']
    expected = torch.zeros(len(corpus), dtype=torch.bool)
    expected[torch.from_numpy(order[:cursor].copy())] = True
    if visited.dtype != torch.bool or not torch.equal(visited, expected):
        raise ValueError('Visited prefix differs from exact frozen order')
    chunks = settings['batch_size'] * settings['accumulation_steps']
    if cursor != len(corpus) and cursor % chunks:
        raise ValueError('Checkpoint is not at an optimizer-update boundary')
    expected_step = epoch * ((len(corpus) + chunks - 1) // chunks) + (cursor + chunks - 1) // chunks
    expected_tokens = epoch * corpus.manifest['target_tokens'] + int((corpus.index['length'][order[:cursor]].astype(np.uint64) - 1).sum())
    if state['step'] != expected_step or state['tokens_seen'] != expected_tokens:
        raise ValueError('Update/token clocks differ from exact visited prefix')
    for sid, name in ((sid, name) for name, sid in corpus.manifest['sources'].items()):
        rows = order[:cursor][corpus.index['source'][order[:cursor]] == sid]
        item = state['coverage'][name]
        # The native trainer's coverage is cumulative across epochs.
        all_rows = np.flatnonzero(corpus.index['source'] == sid)
        want_chunks = epoch * len(all_rows) + len(rows)
        want_tokens = epoch * int((corpus.index['length'][all_rows].astype(np.uint64) - 1).sum()) + int((corpus.index['length'][rows].astype(np.uint64) - 1).sum())
        if item != {'chunks': want_chunks, 'target_tokens': want_tokens}:
            raise ValueError('Per-source coverage differs from visited prefix')
    guard = state.get('router_load_state')
    if settings['router_load_guard'] and (guard is None or guard.get('last_step') != state['step']):
        raise ValueError('Persistent router guard position differs')
    if state['torch_rng'].dtype != torch.uint8 or not state['python_rng'] or len(state['numpy_rng']) != 5:
        raise ValueError('Incomplete RNG state')
    return semantic_contract(settings)


def lineage_for(state, source_path, source_sha256):
    prior = copy.deepcopy(state.get('lineage', []))
    prior.append({'checkpoint_sha256': source_sha256, 'checkpoint_name': str(source_path),
                  'step': state['step'], 'tokens_seen': state['tokens_seen'],
                  'format': state['format'], 'imported_epoch': time.time()})
    return prior
