# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Explicit, strictly checked warm-start conversion for output-gated attention."""
from pathlib import Path
import hashlib
import json
import torch
from model.model_quai import QuAIConfig, QuAIForCausalLM
from trainer.chat_training import load_policy, save_policy


def enable_headwise_gate(source, tokenizer, output, legacy_config=None, max_parameters=64_000_000):
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise ValueError("Gate migration expects a local .pth file and its original metadata/config")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory; source weights are never overwritten")
    original, _ = load_policy(source, tokenizer, legacy_config)
    if original.config.use_moe or original.config.output_attention_gate != "none":
        raise ValueError("Migration expects a dense checkpoint without an output gate")
    config = original.config.to_dict()
    config["output_attention_gate"] = "headwise"
    converted = QuAIForCausalLM(QuAIConfig(**config))
    old, new = original.state_dict(), converted.state_dict()
    expected = {f"model.layers.{i}.self_attn.output_gate.{suffix}"
                for i in range(original.config.num_hidden_layers) for suffix in ("weight", "bias")}
    if set(new) - set(old) != expected or set(old) - set(new):
        raise ValueError("Unexpected architecture difference; migration refuses arbitrary missing keys")
    state = {key: old[key] if key in old else torch.zeros_like(value) for key, value in new.items()}
    converted.load_state_dict(state, strict=True)
    count = sum(p.numel() for p in converted.parameters())
    if count > max_parameters:
        raise ValueError(f"Converted model has {count} parameters; cap={max_parameters}")
    original.eval(); converted.eval()
    generator = torch.Generator().manual_seed(17)
    ids = torch.randint(3, len(tokenizer), (1, 12), generator=generator)
    # Both functions use identical CPU math kernels; multiply-by-one must be exact.
    for model in (original, converted):
        for layer in model.model.layers:
            layer.self_attn.backend = "math"
    with torch.no_grad():
        a, b = original(ids).logits, converted(ids).logits
    if not torch.equal(a, b):
        raise ValueError("Identity initialization failed to preserve initial logits")
    if not all(torch.equal(value, converted.state_dict()[key]) for key, value in old.items()):
        raise ValueError("An existing tensor changed during migration")
    save_policy(converted, tokenizer, output, "attention_gate_warmstart")
    report = {"source": str(source.resolve()),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "output": str((output / 'model.pth').resolve()),
              "parameters_before": sum(p.numel() for p in original.parameters()),
              "parameters_after": count, "new_keys": sorted(expected),
              "new_parameters_initialization": "all zeros; gate=2*sigmoid(0)=1",
              "existing_tensors_unchanged": True, "initial_logits_bit_equal_cpu_math": True,
              "strict_load": True, "architecture": "softmax GQA with headwise output gate; not DeltaNet"}
    (output / "migration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
