"""Transparent local generation for the new model and the old dialogue baseline."""

import argparse
import hashlib
import io
from pathlib import Path

import torch

from dialogue_data import ROOT, DialogueTokenizer
from model import GPTConfig, MiniGPT, require_cuda
from modern_model import ModernConfig, ModernGPT
from modern_tokenizer import ModernTokenizer


def load_bundle(path):
    blob = Path(path).read_bytes()
    fingerprint = hashlib.sha256(blob).hexdigest()
    state = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    del blob
    device = require_cuda()
    if state.get("task") == "modern_dialogue" and state.get("format_version") == 2:
        model = ModernGPT(ModernConfig(**state["model_config"])).to(device)
        tokenizer = ModernTokenizer(state["tokenizer_json"])
        architecture = "modern_gpt_v2"
    elif state.get("task") == "dialogue" and state.get("format_version") == 1:
        model = MiniGPT(GPTConfig(**state["model_config"])).to(device)
        tokenizer = DialogueTokenizer(state["vocabulary"])
        architecture = "dialogue_v1_baseline"
    else:
        raise ValueError("Only this project's local dialogue checkpoints are accepted.")
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    metadata = {"checkpoint_sha256": fingerprint, "step": state["step"], "architecture": architecture,
                "parameters": sum(parameter.numel() for parameter in model.parameters())}
    return model, tokenizer, metadata


@torch.inference_mode()
def generate_reply(model, tokenizer, messages, tokens=96, temperature=.7, seed=123, top_k=40):
    model.eval()
    prompt, removed = tokenizer.prompt(messages, model.config.context_length, reserve_tokens=tokens)
    inputs = torch.tensor([prompt], dtype=torch.long, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    output, stop = [], "length_limit"
    for _ in range(tokens):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(inputs, last_only=True) if isinstance(model, ModernGPT) else model(inputs)
        values = logits[0, -1].float()
        values[[tokenizer.pad, tokenizer.bos, tokenizer.user, tokenizer.assistant, tokenizer.unk]] = -float("inf")
        if temperature == 0:
            token = values.argmax().item()
        else:
            values /= temperature
            threshold = values.topk(min(top_k, len(values))).values[-1]
            values.masked_fill_(values < threshold, -float("inf"))
            token = torch.multinomial(values.softmax(-1), 1, generator=generator).item()
        if token == tokenizer.eot:
            stop = "end_of_turn"
            break
        output.append(token)
        inputs = torch.cat((inputs, torch.tensor([[token]], dtype=torch.long, device="cuda")), dim=1)
    return {"text": tokenizer.decode(output), "stop_reason": stop,
            "generated_tokens": len(output), "prompt_tokens": len(prompt), "history_pairs_removed": removed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/dialogue-68m/sft/best.pt")
    parser.add_argument("--prompt")
    parser.add_argument("--temperature", type=float, default=.7)
    parser.add_argument("--tokens", type=int, default=160)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, tokenizer, metadata = load_bundle(args.checkpoint)
    print(f"本机对话实验 | {metadata['parameters']:,} 参数 | {torch.cuda.get_device_name()} | step {metadata['step']}")
    print(f"检查点: {args.checkpoint.resolve()}")
    if args.prompt is not None:
        result = generate_reply(model, tokenizer, [{"role": "user", "content": args.prompt}], args.tokens, args.temperature)
        print(result["text"])
        print(f"[{result['stop_reason']}]")
        return
    print("/reset 清空历史；/quit 退出。小模型回答可能有错误，请结合实测报告判断。")
    history = []
    turn = 0
    while True:
        try:
            text = input("\n你> ").strip()
            if text in ("/quit", "/exit"):
                break
            if text == "/reset":
                history = []
                print("历史已清空。")
                continue
            if not text:
                continue
            messages = history + [{"role": "user", "content": text}]
            try:
                result = generate_reply(model, tokenizer, messages, args.tokens, args.temperature, 123 + turn)
            except ValueError as error:
                print(error)
                continue
            print("助手> " + result["text"])
            if result["stop_reason"] == "length_limit":
                print("[达到本轮长度上限]")
            if result["history_pairs_removed"]:
                print(f"[已移除最早 {result['history_pairs_removed']} 轮历史]")
            if result["text"]:
                history = messages[result["history_pairs_removed"]*2:] + [{"role": "assistant", "content": result["text"]}]
            turn += 1
        except (KeyboardInterrupt, EOFError):
            break


if __name__ == "__main__":
    main()
