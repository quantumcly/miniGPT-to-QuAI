"""FP32 AdamW with CPU moments and chunked host updates for a single GPU."""
from collections import defaultdict
import copy
import math
import torch


class CPUAdamW(torch.optim.Optimizer):
    """Parameters/gradients stay on their device; moments always live on CPU.

    Only one parameter tensor's gradient, updated value and denominator are
    copied at a time. This trades PCIe traffic and CPU work for GPU memory.
    """
    def __init__(self, params, lr=1e-3, betas=(.9, .999), eps=1e-8, weight_decay=.01):
        if lr < 0 or eps <= 0 or weight_decay < 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError("Invalid AdamW hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        if any(p.dtype != torch.float32 for group in self.param_groups for p in group['params']):
            raise ValueError("CPUAdamW requires FP32 parameters; use autocast for BF16 compute")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise ValueError("Sparse gradients are unsupported")
                gradient = parameter.grad.detach().to(device='cpu', dtype=torch.float32, copy=True)
                state = self.state[parameter]
                if not state:
                    state.update(step=0, exp_avg=torch.zeros_like(gradient), exp_avg_sq=torch.zeros_like(gradient))
                state['step'] += 1
                step = state['step']
                moment, variance = state['exp_avg'], state['exp_avg_sq']
                moment.lerp_(gradient, 1 - beta1)
                variance.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                value = parameter.detach().to(device='cpu', copy=True)
                value.mul_(1 - group['lr'] * group['weight_decay'])
                denominator = variance.sqrt().div_(math.sqrt(1 - beta2**step)).add_(group['eps'])
                value.addcdiv_(moment, denominator, value=-group['lr'] / (1 - beta1**step))
                parameter.copy_(value)
        return loss

    def state_dict(self):
        result = super().state_dict()
        result['optimizer_format'] = 'cpu_adamw_fp32_v1'
        return result

    def load_state_dict(self, state_dict):
        if state_dict.get('optimizer_format') != 'cpu_adamw_fp32_v1':
            raise ValueError("CPUAdamW checkpoint identity differs")
        saved_groups = state_dict['param_groups']
        if len(saved_groups) != len(self.param_groups) or any(len(a['params']) != len(b['params']) for a, b in zip(saved_groups, self.param_groups)):
            raise ValueError("Optimizer parameter groups differ")
        state, groups = defaultdict(dict), []
        for saved, current in zip(saved_groups, self.param_groups):
            group = {key: copy.deepcopy(value) for key, value in saved.items() if key != 'params'}
            group['params'] = current['params']
            for identifier, parameter in zip(saved['params'], current['params']):
                values = state_dict['state'].get(identifier, {})
                if values:
                    if set(values) != {'step', 'exp_avg', 'exp_avg_sq'} or not isinstance(values['step'], int):
                        raise ValueError("Invalid CPUAdamW state schema")
                    for key in ('exp_avg', 'exp_avg_sq'):
                        tensor = values[key]
                        if tensor.shape != parameter.shape or tensor.device.type != 'cpu' or tensor.dtype != torch.float32:
                            raise ValueError("CPUAdamW moments must match FP32 CPU parameter shapes")
                    state[parameter] = dict(values)
            groups.append(group)
        self.state, self.param_groups = state, groups


def build_optimizer(parameters, name, **kwargs):
    parameters = list(parameters)
    if name == 'cpu-adamw':
        return CPUAdamW(parameters, **kwargs)
    if name != 'adamw':
        raise ValueError("Unknown optimizer")
    cuda_parameters = [p for p in parameters if p.device.type == 'cuda']
    if cuda_parameters:
        required_floor = sum(p.numel() * 16 for p in cuda_parameters)
        total = torch.cuda.get_device_properties(cuda_parameters[0].device).total_memory
        if required_floor >= total:
            raise ValueError("FP32 AdamW parameters, gradients and moments exceed GPU capacity; use --optimizer cpu-adamw")
    return torch.optim.AdamW(parameters, foreach=False, **kwargs)
