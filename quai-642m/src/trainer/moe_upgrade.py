# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Dense-to-MoE upcycling by function-preserving SwiGLU channel replication."""
import copy
import math
import torch
from model.model_quai import QuAIConfig, QuAIForCausalLM, MOEFeedForward


def parameter_report(model):
    total = sum(p.numel() for p in model.parameters())
    experts = sum(p.numel() for layer in model.model.layers if isinstance(layer.mlp, MOEFeedForward)
                  for expert in layer.mlp.experts for p in expert.parameters())
    routers = sum(p.numel() for layer in model.model.layers if isinstance(layer.mlp, MOEFeedForward) for p in layer.mlp.gate.parameters())
    shared = total - experts - routers
    active = shared + routers + experts * model.config.num_experts_per_tok // model.config.num_experts if model.config.use_moe else total
    return {'total_parameters': total, 'shared_parameters': shared, 'routed_expert_parameters': experts,
            'router_parameters': routers, 'active_parameters_per_token': active,
            'active_parameter_count_is_not_a_measured_speedup': True,
            'fp32_gpu_adamw_floor_gib': 16 * total / 1024**3,
            'fp32_gpu_parameters_and_gradients_gib': 8 * total / 1024**3}


@torch.no_grad()
def upcycle_dense(source, experts=8, top_k=2, expert_width=4224, seed=20261028):
    if source.config.use_moe:
        raise ValueError("Upcycling requires an explicitly dense source")
    old_width = source.config.intermediate_size
    if expert_width < old_width:
        raise ValueError("Function-preserving replication cannot shrink the dense FFN")
    config_data = copy.deepcopy(source.config.to_dict())
    config_data.update(use_moe=True, num_experts=experts, num_experts_per_tok=top_k,
                       moe_intermediate_size=expert_width, norm_topk_prob=True,
                       router_aux_loss_coef=5e-4)
    torch.manual_seed(seed)
    target = QuAIForCausalLM(QuAIConfig(**config_data))
    source_state = source.state_dict()
    for name, value in target.state_dict().items():
        if '.mlp.' not in name:
            if name not in source_state or source_state[name].shape != value.shape:
                raise ValueError(f"Shared parameter is not compatible: {name}")
            value.copy_(source_state[name])
    mapping = torch.arange(expert_width) % old_width
    copies = torch.bincount(mapping, minlength=old_width)
    for before, after in zip(source.model.layers, target.model.layers):
        for expert in after.mlp.experts:
            expert.gate_proj.weight.copy_(before.mlp.gate_proj.weight[mapping])
            expert.up_proj.weight.copy_(before.mlp.up_proj.weight[mapping])
            expert.down_proj.weight.copy_(before.mlp.down_proj.weight[:, mapping] / copies[mapping])
        # Independent routing breaks training symmetry without perturbing the
        # initial expert function. All widened experts initially compute the same map.
        after.mlp.gate.weight.normal_(mean=0., std=1e-3)
    return target


def routing_statistics(model):
    report = []
    for index, layer in enumerate(model.model.layers):
        if isinstance(layer.mlp, MOEFeedForward) and hasattr(layer.mlp, 'last_router_counts'):
            report.append({'layer': index, 'valid_tokens': layer.mlp.last_router_tokens,
                           'assignments': layer.mlp.last_router_counts.cpu().tolist(),
                           'selection_bias': layer.mlp.router_bias.cpu().tolist() if hasattr(layer.mlp, 'router_bias') else None})
    return report


def collect_router_counts(model, accumulated=None):
    """Collect once after each original forward, never inside recomputation."""
    counts = [layer.mlp.last_router_counts.detach().clone() for layer in model.model.layers if isinstance(layer.mlp, MOEFeedForward)]
    if accumulated is None:
        return counts
    for total, current in zip(accumulated, counts):
        total.add_(current)
    return accumulated


@torch.no_grad()
def update_router_bias(model, accumulated):
    """Batch-level loss-free balancing, exactly once after an optimizer step.

    Bias affects expert selection only; mixture weights use unbiased sigmoid
    affinity. Persistent buffers are included in model and training checkpoints.
    """
    if accumulated is None:
        return
    layers = [layer.mlp for layer in model.model.layers if isinstance(layer.mlp, MOEFeedForward)]
    if len(layers) != len(accumulated):
        raise ValueError('Router count layers differ')
    for layer, counts in zip(layers, accumulated):
        if hasattr(layer, 'router_bias'):
            direction = torch.sign(counts.float().mean() - counts.float())
            layer.router_bias.add_(direction * layer.config.router_bias_update_rate)
            layer.router_bias.sub_(layer.router_bias.mean())


def collect_router_observations(model, accumulated=None):
    """Detach immediately after the original forward, before recomputation."""
    current=[layer.mlp.last_router_observation.detach().clone() for layer in model.model.layers
             if isinstance(layer.mlp,MOEFeedForward)]
    if accumulated is None:
        return current
    for total,value in zip(accumulated,current):
        maximum=total[3].clone()
        total.add_(value)
        total[3]=torch.maximum(maximum,value[3])
    return accumulated


def collect_source_router_counts(model,source_grid,token_mask,source_count,accumulated=None):
    sources=source_grid.reshape(-1)[token_mask.reshape(-1).bool()]
    rows=[]
    for layer in model.model.layers:
        if isinstance(layer.mlp,MOEFeedForward):
            experts=layer.mlp.config.num_experts
            indices=layer.mlp.last_router_indices
            if len(indices)!=len(sources): raise ValueError('Source/router valid positions differ')
            rows.append(torch.bincount((sources[:,None]*experts+indices).flatten(),
                minlength=source_count*experts).reshape(source_count,experts))
    current=torch.stack(rows)
    if accumulated is None: return current
    return accumulated.add_(current)


def router_observation_summary(accumulated):
    summaries=[]
    for row in accumulated:
        n,total,squares,maximum,saturated,elements,entropy,mass=row.cpu().tolist()
        mean=total/elements
        summaries.append({'valid_input_tokens':int(n),'logit_mean':mean,
            'logit_std':math.sqrt(max(0.,squares/elements-mean*mean)),
            'logit_max_abs':maximum,'sigmoid_saturation_fraction':saturated/elements,
            'normalized_affinity_entropy':entropy/n/math.log(elements/n),
            'mean_selected_gate_mass':mass/n})
    return summaries


@torch.no_grad()
def router_gradient_summary(model):
    """Full gate/expert L2 norms after clipping; one host transfer per layer."""
    result=[]
    for layer in model.model.layers:
        if not isinstance(layer.mlp,MOEFeedForward): continue
        module=layer.mlp
        def norm(parameters):
            values=[torch.linalg.vector_norm(p.grad.detach())**2 for p in parameters if p.grad is not None]
            return torch.stack(values).sum().sqrt() if values else module.gate.weight.new_zeros(())
        packed=torch.stack([norm(module.gate.parameters())]+[norm(expert.parameters()) for expert in module.experts]).cpu().tolist()
        result.append({'router_grad_l2_after_clip':packed[0],'expert_grad_l2_after_clip':packed[1:]})
    return result


def load_summary(assignments):
    result=[]
    for layer,counts in enumerate(assignments):
        if not counts or any(not isinstance(n,int) or n<0 for n in counts): raise ValueError('Invalid expert counts')
        total=sum(counts)
        if not total: raise ValueError('Empty routing observation')
        experts=len(counts); mean=total/experts; shares=[n/total for n in counts]
        entropy=-sum(p*math.log(p) for p in shares if p)
        result.append({'layer':layer,'assignments':counts,'shares':shares,'min_share':min(shares),'max_share':max(shares),
            'cv':math.sqrt(sum((n-mean)**2 for n in counts)/experts)/mean,
            'max_relative_load':max(counts)/mean,'normalized_entropy':entropy/math.log(experts),
            'effective_experts':math.exp(entropy),'zero_experts':[i for i,n in enumerate(counts) if not n]})
    return result


class RouterLoadGuard:
    """Persistent multi-update load gate; never enforces per-sequence uniformity."""
    def __init__(self,window=16,warmup=16,consecutive=2,state=None):
        self.window,self.warmup,self.consecutive=window,warmup,consecutive
        self.history=[]; self.bad_streak=0; self.last_step=0
        if state is not None:
            if state['policy']!=self.policy(): raise ValueError('Router load policy changed on resume')
            self.history=state['history']; self.bad_streak=state['bad_streak']; self.last_step=state['last_step']

    def policy(self):
        return {'window':self.window,'warmup':self.warmup,'consecutive':self.consecutive,
            'warning_min_share':.02,'warning_cv':.75,'warning_max_relative':3.,
            'hard_min_share':.001,'hard_cv':1.5,'hard_effective_experts':3.}

    def state_dict(self):
        return {'policy':self.policy(),'history':self.history,'bad_streak':self.bad_streak,'last_step':self.last_step}

    def observe(self,assignments,step):
        if step!=self.last_step+1: raise ValueError('Router window step lineage differs')
        load_summary(assignments)
        self.last_step=step; self.history.append(assignments); self.history=self.history[-self.window:]
        sums=[[sum(record[layer][expert] for record in self.history) for expert in range(len(counts))]
              for layer,counts in enumerate(assignments)]
        summaries=load_summary(sums)
        warnings=[x['layer'] for x in summaries if x['min_share']<.02 or x['cv']>.75 or x['max_relative_load']>3.]
        hard=[x['layer'] for x in summaries if x['min_share']<.001 or x['cv']>1.5 or x['effective_experts']<3.]
        checked=step>self.warmup and step%self.window==0 and len(self.history)==self.window
        if checked: self.bad_streak=self.bad_streak+1 if hard else 0
        return {'window_steps':[max(1,step-len(self.history)+1),step],'layers':summaries,
            'warning_layers':warnings,'hard_violation_layers':hard,'checked_for_stop':checked,
            'bad_streak':self.bad_streak,'stop_requested':checked and self.bad_streak>=self.consecutive,
            'policy':self.policy()}
