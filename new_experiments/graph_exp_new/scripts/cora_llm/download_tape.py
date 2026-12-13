"""Download TAPE's Cora raw text (cora_orig) and released GPT-3.5 responses on the VM.

Clones https://github.com/XiaoxinHe/TAPE into --tape_dir if missing, parses
Google Drive links from TAPE's README.md, and downloads/extracts:
  <tape_dir>/dataset/cora_orig
  <tape_dir>/gpt_responses/Cora (or cora)

If --tape_dir already contains both folders, exits cleanly without network calls.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import zipfile


TAPE_REPO_URL = "https://github.com/XiaoxinHe/TAPE.git"


def _has_cora_orig(tape_dir: str) -> bool:
    for rel in ("dataset/cora_orig/cora.content", "dataset/cora_orig/cora",
                "dataset/cora_orig/cora.pt", "cora_orig/cora.content", "cora_orig/cora"):
        if os.path.isfile(os.path.join(tape_dir, rel)):
            return True
    return False


def _has_gpt_responses(tape_dir: str) -> bool:
    for rel in ("gpt_responses/Cora", "gpt_responses/cora", "dataset/cora_gpt", "cora_gpt"):
        d = os.path.join(tape_dir, rel)
        if os.path.isdir(d) and any(f.endswith((".json", ".txt")) for f in os.listdir(d)):
            return True
    return False


def _extract_drive_links(readme_path: str) -> dict[str, str]:
    """Extract Google Drive file IDs associated with cora_orig and gpt_responses."""
    txt = open(readme_path, encoding="utf-8", errors="replace").read()
    links: dict[str, str] = {}
    for line in txt.splitlines():
        urls = re.findall(r"https://drive\.google\.com/(?:file/d/|open\?id=)([A-Za-z0-9_-]+)", line)
        if not urls:
            # Also match sharing links with ?id=
            urls = re.findall(r"drive\.google\.com[^\s)\"']*id=([A-Za-z0-9_-]+)", line)
        if not urls:
            continue
        low = line.lower()
        if "cora_orig" in low or ("cora" in low and "orig" in low):
            links.setdefault("cora_orig", urls[0])
        elif "gpt_responses" in low or ("gpt" in low and "response" in low):
            links.setdefault("gpt_responses", urls[0])
        elif "cora" in low and "gpt" in low:
            links.setdefault("gpt_responses", urls[0])
    return links


def _gdown_and_unzip(file_id: str, zip_path: str, dest_dir: str) -> None:
    import gdown

    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"[download] {url} -> {zip_path}", flush=True)
    out = gdown.download(url, zip_path, quiet=False, fuzzy=True)
    if not out or not os.path.exists(zip_path):
        raise RuntimeError(f"gdown failed for Google Drive id={file_id}")
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    print(f"[download] extracted -> {dest_dir}", flush=True)


def _normalize_extracted_dirs(tape_dir: str) -> None:
    # Ensure dataset/cora_orig and gpt_responses/Cora are placed where loaders expect them
    for src_rel, dst_rel in [
        ("cora_orig", "dataset/cora_orig"),
        ("dataset/cora_orig/cora_orig", "dataset/cora_orig"),
        ("Cora", "gpt_responses/Cora"),
        ("cora", "gpt_responses/cora"),
        ("gpt_responses/gpt_responses/Cora", "gpt_responses/Cora"),
        ("gpt_responses/gpt_responses/cora", "gpt_responses/cora"),
    ]:
        src = os.path.join(tape_dir, src_rel)
        dst = os.path.join(tape_dir, dst_rel)
        if os.path.isdir(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape_dir", default="./data/cora_llm/TAPE")
    args = p.parse_args()

    tape_dir = os.path.abspath(args.tape_dir)
    if not os.path.isdir(tape_dir):
        os.makedirs(os.path.dirname(tape_dir), exist_ok=True)
        print(f"[download] cloning {TAPE_REPO_URL} -> {tape_dir}", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", TAPE_REPO_URL, tape_dir], check=True)

    _normalize_extracted_dirs(tape_dir)
    if _has_cora_orig(tape_dir) and _has_gpt_responses(tape_dir):
        print(f"[download] TAPE Cora raw text + GPT responses ready at {tape_dir}", flush=True)
        return

    readme = os.path.join(tape_dir, "README.md")
    if not os.path.isfile(readme):
        raise FileNotFoundError(f"Missing {readme}; cannot discover TAPE download links.")
    links = _extract_drive_links(readme)
    tmp_zips = os.path.join(tape_dir, "_downloads")

    if not _has_cora_orig(tape_dir):
        fid = os.environ.get("TAPE_CORA_ORIG_ID") or links.get("cora_orig")
        if not fid:
            raise RuntimeError(
                f"Could not find cora_orig Google Drive link in {readme}. "
                "Set TAPE_CORA_ORIG_ID or download dataset/cora_orig manually."
            )
        _gdown_and_unzip(fid, os.path.join(tmp_zips, "cora_orig.zip"),
                         os.path.join(tape_dir, "dataset"))
        _normalize_extracted_dirs(tape_dir)

    if not _has_gpt_responses(tape_dir):
        fid = os.environ.get("TAPE_GPT_RESPONSES_ID") or links.get("gpt_responses")
        if not fid:
            raise RuntimeError(
                f"Could not find gpt_responses Google Drive link in {readme}. "
                "Set TAPE_GPT_RESPONSES_ID or download gpt_responses/Cora manually."
            )
        _gdown_and_unzip(fid, os.path.join(tmp_zips, "gpt_responses.zip"), tape_dir)
        _normalize_extracted_dirs(tape_dir)

    if not (_has_cora_orig(tape_dir) and _has_gpt_responses(tape_dir)):
        raise RuntimeError(
            f"TAPE download incomplete under {tape_dir}: "
            f"cora_orig={_has_cora_orig(tape_dir)}, gpt_responses={_has_gpt_responses(tape_dir)}"
        )
    print(f"[download] TAPE Cora raw text + GPT responses ready at {tape_dir}", flush=True)


if __name__ == "__main__":
    main()
