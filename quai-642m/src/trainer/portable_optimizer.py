"""FP32 AdamW with a device-independent CPU checkpoint representation."""
import copy
import torch
from trainer.cpu_adamw import CPUAdamW

FORMAT = 'cpu_adamw_fp32_v1'
GROUP_KEYS = ('lr', 'betas', 'eps', 'weight_decay', 'params')


def validate_canonical(state):
    if state.get('optimizer_format') != FORMAT:
        raise ValueError('Require the canonical FP32 AdamW checkpoint')
    identifiers = [p for g in state['param_groups'] for p in g['params']]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError('Duplicate optimizer parameter identity')
    if not set(state['state']).issubset(identifiers):
        raise ValueError('Unknown optimizer parameter identity')
    for value in state['state'].values():
        if set(value) != {'step', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('AdamW checkpoint schema differs')
        if type(value['step']) is not int or not 0 <= value['step'] < 2**24:
            raise ValueError('AdamW step is not exactly representable by fused CUDA AdamW')
        for name in ('exp_avg', 'exp_avg_sq'):
            x = value[name]
            if x.device.type != 'cpu' or x.dtype != torch.float32 or not bool(torch.isfinite(x).all()):
                raise ValueError('Require finite CPU FP32 AdamW moments')
        if value['exp_avg'].shape != value['exp_avg_sq'].shape or bool((value['exp_avg_sq'] < 0).any()):
            raise ValueError('Invalid AdamW variance')


class PortableGPUAdamW(torch.optim.AdamW):
    """Use fused CUDA updates, export the unchanged CPUAdamW state schema."""
    def __init__(self, params, **kwargs):
        params = list(params)
        if any(p.device.type != 'cuda' or p.dtype != torch.float32 for p in params):
            raise ValueError('GPU AdamW requires CUDA FP32 parameters')
        super().__init__(params, foreach=False, fused=True, **kwargs)

    def state_dict(self):
        native = super().state_dict()
        result = {'optimizer_format': FORMAT, 'state': {}, 'param_groups': []}
        for group in native['param_groups']:
            result['param_groups'].append({k: copy.deepcopy(group[k]) for k in GROUP_KEYS})
        for key, value in native['state'].items():
            result['state'][key] = {
                'step': int(value['step'].item()),
                'exp_avg': value['exp_avg'].detach().to('cpu', copy=True),
                'exp_avg_sq': value['exp_avg_sq'].detach().to('cpu', copy=True),
            }
        return result

    def load_state_dict(self, state):
        validate_canonical(state)
        if len(state['param_groups']) != len(self.param_groups):
            raise ValueError('Optimizer parameter groups differ')
        native = {'state': {}, 'param_groups': []}
        for saved, current in zip(state['param_groups'], self.param_groups):
            if len(saved['params']) != len(current['params']):
                raise ValueError('Optimizer parameter group size differs')
            group = {k: copy.deepcopy(saved[k]) for k in GROUP_KEYS}
            group.update(fused=True, foreach=False, amsgrad=False, maximize=False,
                         capturable=False, differentiable=False, decoupled_weight_decay=True)
            native['param_groups'].append(group)
            for key, parameter in zip(saved['params'], current['params']):
                if key not in state['state']:
                    continue
                value = state['state'][key]
                if value['exp_avg'].shape != parameter.shape:
                    raise ValueError('AdamW moment shape differs from parameter')
                native['state'][key] = {
                    'step': torch.tensor(float(value['step']), dtype=torch.float32, device=parameter.device),
                    'exp_avg': value['exp_avg'].to(parameter.device, copy=True),
                    'exp_avg_sq': value['exp_avg_sq'].to(parameter.device, copy=True),
                }
        return super().load_state_dict(native)


def build_portable_optimizer(parameters, name, **kwargs):
    if name == 'cpu-adamw':
        return CPUAdamW(parameters, **kwargs)
    if name == 'adamw':
        return PortableGPUAdamW(parameters, **kwargs)
    raise ValueError('Unknown portable optimizer')
