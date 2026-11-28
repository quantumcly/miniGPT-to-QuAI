"""Save trusted local checkpoints, including the state needed to resume training."""

from pathlib import Path

import torch

from model import GPTConfig, MiniGPT


def atomic_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_checkpoint(path):
    # weights_only accepts this project's tensors and primitive metadata.
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format.")
    return state


def capture_rng(train_generator):
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
        "batch_generator": train_generator.get_state(),
    }


def restore_rng(state, train_generator):
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])
    train_generator.set_state(state["batch_generator"])


def load_model(path, device):
    state = read_checkpoint(path)
    model = MiniGPT(GPTConfig(**state["model_config"])).to(device)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return model, state
