"""Fetch one inference checkpoint from the tagged release and verify before installing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
BASE = "https://github.com/quantumcly/miniGPT-to-QuAI/releases/download"

def valid(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"]

def install(key, local):
    manifest = json.loads((ROOT / "weights.json").read_text("utf8"))
    model = manifest["models"][key]
    destination = ROOT / model["path"]
    if destination.exists():
        if not valid(destination, model):
            raise SystemExit(f"Existing file has a different checksum: {destination}")
        print(f"Verified {destination}")
        return
    cache = ROOT / ".weight-cache"
    cache.mkdir(exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        output = Path(temp) / "checkpoint"
        with output.open("wb") as out:
            for record in model["assets"]:
                name = record["name"]
                part = (local or cache) / name
                if not valid(part, record):
                    if local:
                        raise SystemExit(f"Missing or damaged asset: {name}")
                    print(f"Downloading {name}", flush=True)
                    url = f"{BASE}/{manifest['release']}/{name}"
                    partial = Path(temp) / "download"
                    with urlopen(Request(url, headers={"User-Agent":"QuAI-checkpoint-downloader"}), timeout=180) as src, partial.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024*1024)
                    if not valid(partial, record):
                        raise SystemExit(f"Checksum mismatch: {name}")
                    os.replace(partial, part)
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out, 1024*1024)
        if not valid(output, model):
            raise SystemExit("Assembled checkpoint did not match the published hash")
        os.replace(output, destination)
    print(f"Verified {destination}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("dense","quai"))
    parser.add_argument("--from-dir", type=Path, help="Use downloaded Release assets offline")
    args = parser.parse_args()
    install(args.model, args.from_dir)
