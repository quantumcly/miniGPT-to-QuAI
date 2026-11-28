"""Download pinned public text datasets only, validating sizes and SHA256."""

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "jingyaogong/minimind_dataset"
REVISION = "312afb4f76391145c6902f765bb51691c09a12f5"
FILES = ["README.md", "pretrain_t2t_mini.jsonl", "sft_t2t_mini.jsonl"]


def main():
    destination = ROOT / "data/modern-source"
    destination.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?recursive=true", timeout=60) as response:
        tree = json.load(response)
    metadata = {item["path"]: item for item in tree}
    (destination / "repository-tree.json").write_text(json.dumps(tree, indent=2), encoding="utf-8")

    def download(name):
        info = metadata[name]
        path = destination / name
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
        expected_hash = info.get("lfs", {}).get("oid", "").removeprefix("sha256:")
        if not path.exists() or path.stat().st_size != info["size"]:
            part = path.with_suffix(path.suffix + ".part")
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as handle:
                        last = time.monotonic()
                        while block := response.read(4 * 1024 * 1024):
                            handle.write(block)
                            if time.monotonic() - last > 15:
                                print(f"{name}: {handle.tell()/2**20:.0f}/{info['size']/2**20:.0f} MiB", flush=True)
                                last = time.monotonic()
                    if part.stat().st_size != info["size"]:
                        raise ValueError(f"Incomplete file: {name}")
                    part.replace(path)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        sha = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        if expected_hash and sha != expected_hash:
            raise ValueError(f"SHA256 mismatch: {name}")
        print(f"Verified {name}: {info['size']:,} bytes", flush=True)
        return {"file": name, "url": url, "bytes": info["size"], "sha256": sha,
                "upstream_sha256": expected_hash or None}

    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(download, FILES))
    report = {"repository": REPO, "revision": REVISION, "files": records,
              "pretrained_weights_downloaded": False,
              "purpose": "personal noncommercial local learning",
              "license": "Apache-2.0 and CC-BY-NC-2.0 metadata; original dataset card retained"}
    (destination / "source.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
