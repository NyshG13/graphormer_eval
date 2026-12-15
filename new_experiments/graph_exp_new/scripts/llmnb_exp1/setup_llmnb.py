"""Clone LLMNodeBed at the pinned commit and download its released Cora files (checksummed)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
with open(os.path.join(ROOT, "configs", "llmnb_exp1", "experiment.json"), encoding="utf-8") as _f:
    NB = json.load(_f)["llmnodebed"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: str, digest: str) -> None:
    if os.path.exists(dest) and sha256(dest) == digest:
        print(f"[setup] ok {dest}", flush=True)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            got = sha256(dest + ".part")
            if got != digest:
                raise RuntimeError(f"checksum mismatch: got {got}, expected {digest}")
            os.replace(dest + ".part", dest)
            print(f"[setup] downloaded {dest}", flush=True)
            return
        except Exception as e:  # network errors and bad checksums are both worth a retry
            print(f"[setup] attempt {attempt}/3 failed for {url}: {e}", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"Could not download {url}")


def checkout(root: str) -> None:
    if not os.path.isdir(os.path.join(root, ".git")):
        os.makedirs(os.path.dirname(root), exist_ok=True)
        subprocess.run(["git", "clone", "-q", NB["repo"], root], check=True)
    subprocess.run(["git", "-C", root, "checkout", "-q", NB["commit"]], check=True)
    head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != NB["commit"]:
        raise RuntimeError(f"LLMNodeBed is at {head}, expected {NB['commit']}")


def check_cora(path: str) -> None:
    import torch
    g = torch.load(path, map_location="cpu", weights_only=False)  # checksum already verified
    sizes = tuple(int(g[m].sum()) for m in ("train_mask", "val_mask", "test_mask"))
    if g.num_nodes != 2708 or len(g.raw_texts) != 2708 or sizes != (140, 500, 2068):
        raise RuntimeError(f"Unexpected cora.pt contents: {g.num_nodes} nodes, split sizes {sizes}")
    print(f"[setup] cora.pt: 2708 nodes, official split {sizes}", flush=True)


def check_explanations(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if sorted(r["idx"] for r in rows) != list(range(2708)) or any(not r["answer"].strip() for r in rows):
        raise RuntimeError(f"{path} does not hold one explanation per node")
    print("[setup] 2708 Mistral-7B explanations", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nb_root", required=True)
    p.add_argument("--quick_root", default="",
                   help="Also create a second checkout sharing datasets/, so a smoke test cannot "
                        "overwrite the full run's fine-tuned LM features")
    args = p.parse_args()
    root = os.path.abspath(args.nb_root)
    checkout(root)
    for rel, spec in NB["files"].items():
        fetch(f"{NB['hf_base']}/{spec['src']}", os.path.join(root, rel), spec["sha256"])
    check_cora(os.path.join(root, "datasets", "cora.pt"))
    expl = os.path.join(root, "results", "TAPE", "Mistral-7B")
    check_explanations(os.path.join(expl, "cora.json"))

    if args.quick_root:
        quick = os.path.abspath(args.quick_root)
        checkout(quick)
        os.makedirs(os.path.join(quick, "results", "TAPE"), exist_ok=True)
        for src, dst in ((os.path.join(root, "datasets"), os.path.join(quick, "datasets")),
                         (expl, os.path.join(quick, "results", "TAPE", "Mistral-7B"))):
            if not os.path.lexists(dst):
                os.symlink(src, dst)


if __name__ == "__main__":
    main()
