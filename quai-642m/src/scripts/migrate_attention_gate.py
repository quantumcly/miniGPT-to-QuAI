# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Create a new gated checkpoint; never silently relax strict loading."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import datasets
import torch
from transformers import AutoTokenizer
from model.model_quai import QuAIConfig
from trainer.attention_upgrade import enable_headwise_gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "model")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    config = QuAIConfig(**json.loads(args.config.read_text())) if args.config else QuAIConfig()
    print(json.dumps(enable_headwise_gate(args.init, tokenizer, args.output, config), indent=2))


if __name__ == "__main__":
    main()
