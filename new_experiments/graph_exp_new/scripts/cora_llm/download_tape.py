"""Download TAPE's Cora raw text (cora_orig) and released GPT-3.5 responses on the VM.

Clones https://github.com/XiaoxinHe/TAPE into --tape_dir if missing, parses
Google Drive links from TAPE's README.md, and downloads/extracts:
  <tape_dir>/dataset/cora_orig
  <tape_dir>/gpt_responses/Cora (or cora)

If --tape_dir already contains both folders, exits cleanly without network calls.
"""

from __future__ import annotations

import argparse
import html as _html
import http.cookiejar
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile


TAPE_REPO_URL = "https://github.com/XiaoxinHe/TAPE.git"


def _has_cora_orig(tape_dir: str) -> bool:
    for rel in ("dataset/cora_orig/cora.content", "dataset/cora_orig/cora",
                "dataset/cora_orig/cora.pt", "cora_orig/cora.content", "cora_orig/cora"):
        if os.path.isfile(os.path.join(tape_dir, rel)):
            return True
    return False


_OTHER_DATASETS = (
    "arxiv", "pubmed", "products", "wikics", "instagram",
    "reddit", "history", "children", "computer", "photo",
)
_CORA_MAX_FILES = 5000


def _dir_json_txt_count(d: str) -> int:
    return sum(1 for fn in os.listdir(d) if fn.endswith((".json", ".txt")) or fn.isdigit())


def _is_non_cora_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    return any(tok in low for tok in _OTHER_DATASETS) or "cora_orig" in low


def _find_gpt_dir(tape_dir: str) -> str | None:
    """Recursively locate the extracted Cora GPT response directory under tape_dir."""
    cora_candidates = []
    for root, dirs, files in os.walk(tape_dir):
        dirs[:] = [x for x in dirs if x not in (".git", "_downloads")]
        if _is_non_cora_path(root):
            continue
        if "gpt_responses" in root.replace("\\", "/").lower() and os.path.basename(root) in ("Cora", "cora"):
            continue
        fset = set(files)
        if ("0.json" in fset or "0.txt" in fset or "0" in fset) and len(files) <= _CORA_MAX_FILES:
            if "cora" in root.lower():
                cora_candidates.append(root)
    if cora_candidates:
        cora_candidates.sort(key=lambda p: (len(p), p))
        return cora_candidates[0]
    return None


def _has_gpt_responses(tape_dir: str) -> bool:
    for rel in ("gpt_responses/Cora", "gpt_responses/cora", "dataset/cora_gpt", "cora_gpt"):
        d = os.path.join(tape_dir, rel)
        if os.path.isdir(d) and (
            os.path.isfile(os.path.join(d, "0.json"))
            or os.path.isfile(os.path.join(d, "0.txt"))
        ):
            n_files = _dir_json_txt_count(d)
            if n_files <= _CORA_MAX_FILES:
                return True
    return False


def _purge_stale_non_cora_gpt(tape_dir: str) -> None:
    """Remove mistakenly extracted non-Cora (e.g. ogbn-arxiv 169k) GPT files."""
    for rel in ("gpt_responses/Cora", "gpt_responses/cora", "dataset/cora_gpt", "cora_gpt"):
        d = os.path.join(tape_dir, rel)
        if os.path.isdir(d) and _dir_json_txt_count(d) > _CORA_MAX_FILES:
            print(f"[download] Removing stale non-Cora GPT dir {d} (> {_CORA_MAX_FILES} files)", flush=True)
            shutil.rmtree(d)
    bad_zip = os.path.join(tape_dir, "_downloads", "gpt_responses.zip")
    if os.path.isfile(bad_zip) and zipfile.is_zipfile(bad_zip):
        with zipfile.ZipFile(bad_zip, "r") as zf:
            names = zf.namelist()[:20]
            if any(any(tok in n.lower() for tok in _OTHER_DATASETS) for n in names) and not any("cora" in n.lower() for n in names):
                print(f"[download] Removing cached non-Cora zip {bad_zip}", flush=True)
                os.remove(bad_zip)


def _extract_drive_links(readme_path: str) -> dict[str, str]:
    """Extract Google Drive IDs associated with Cora cora_orig and gpt_responses."""
    with open(readme_path, encoding="utf-8", errors="replace") as f:
        txt = f.read()

    def _parse_url(url: str) -> tuple[str, str] | None:
        m = re.search(r"drive\.google\.com/drive/folders/([A-Za-z0-9_-]+)", url)
        if m:
            return "folder", m.group(1)
        m = re.search(r"drive\.google\.com/(?:file/d/|uc\?[^)\s]*id=|open\?id=)([A-Za-z0-9_-]+)", url)
        if m:
            return "file", m.group(1)
        m = re.search(r"drive\.google\.com[^\s)\"']*id=([A-Za-z0-9_-]+)", url)
        if m:
            return "file", m.group(1)
        return None

    links: dict[str, str] = {}
    fallback_gpt: str | None = None
    cur_section = ""
    for line in txt.splitlines():
        low = line.lower().strip()
        if low.startswith("#"):
            if "cora" in low:
                cur_section = "cora"
            elif any(tok in low for tok in _OTHER_DATASETS):
                cur_section = "other"

        mentions_other = any(tok in low for tok in _OTHER_DATASETS)
        in_cora_scope = ("cora" in low and not mentions_other) or (cur_section == "cora" and not mentions_other)

        # Collect (link_label, url) pairs: markdown links first, then bare URLs
        items: list[tuple[str, str]] = []
        covered_spans: list[tuple[int, int]] = []
        for m in re.finditer(r"\[([^\]]*)\]\((https?://drive\.google\.com/[^)\s]+)\)", line):
            items.append((m.group(1).lower(), m.group(2)))
            covered_spans.append(m.span())
        for m in re.finditer(r"https?://drive\.google\.com/[^\s)\"'>]+", line):
            if any(a <= m.start() and m.end() <= b for a, b in covered_spans):
                continue
            items.append((low, m.group(0)))

        for lbl, url in items:
            parsed = _parse_url(url)
            if not parsed:
                continue
            kind, fid = parsed
            val = f"folder:{fid}" if kind == "folder" else fid
            if "cora_orig" in lbl or (in_cora_scope and ("orig" in lbl or "raw" in lbl) and "gpt" not in lbl):
                links.setdefault("cora_orig", val)
            elif "gpt" in lbl or "response" in lbl or "expl" in lbl:
                if in_cora_scope:
                    links.setdefault("gpt_responses", val)
                elif not mentions_other and fallback_gpt is None:
                    fallback_gpt = val
            elif "cora_orig" in low and "gpt" not in low:
                links.setdefault("cora_orig", val)
            elif ("gpt" in low or "response" in low) and in_cora_scope:
                links.setdefault("gpt_responses", val)
            elif in_cora_scope and ("orig" in low or "raw" in low):
                links.setdefault("cora_orig", val)

    if "gpt_responses" not in links and fallback_gpt is not None:
        links["gpt_responses"] = fallback_gpt
    return links


def _urllib_gdrive_download(file_id: str, dst_path: str) -> bool:
    """Download a Google Drive file using Python stdlib only (handles virus-scan confirm form)."""
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    headers = {"User-Agent": "Mozilla/5.0"}

    def _fetch_to_file(url: str) -> bytes | None:
        req = urllib.request.Request(url, headers=headers)
        with opener.open(req, timeout=120) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype:
                return resp.read()
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            with open(dst_path, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 256)
            return None

    page = _fetch_to_file(f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t")
    if page is not None:
        html_txt = _html.unescape(page.decode("utf-8", errors="replace"))
        m_act = re.search(r'<form[^>]+action="([^"]+)"', html_txt)
        if m_act:
            action = m_act.group(1)
            params = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', html_txt))
            if "confirm" not in params:
                params["confirm"] = "t"
            q = urllib.parse.urlencode(params)
            sep = "&" if "?" in action else "?"
            page = _fetch_to_file(f"{action}{sep}{q}")
    return page is None and os.path.exists(dst_path) and zipfile.is_zipfile(dst_path)


def _gdown_and_unzip(file_id: str, zip_path: str, dest_dir: str) -> None:
    if file_id.startswith("folder:"):
        folder_id = file_id[len("folder:"):]
        folder_url = f"https://drive.google.com/drive/folders/{folder_id}"
        try:
            import gdown
            if not hasattr(gdown, "download_folder"):
                raise AttributeError("old gdown without download_folder")
        except (ModuleNotFoundError, AttributeError):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "gdown"], check=True)
            import importlib
            import gdown
            importlib.reload(gdown)
        os.makedirs(dest_dir, exist_ok=True)
        print(f"[download] folder {folder_url} -> {dest_dir}", flush=True)
        gdown.download_folder(folder_url, output=dest_dir, quiet=False)
        return

    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    downloaded = os.path.exists(zip_path) and zipfile.is_zipfile(zip_path)
    if downloaded:
        print(f"[download] reusing cached zip {zip_path}", flush=True)
    else:
        print(f"[download] {url} -> {zip_path}", flush=True)
        try:
            downloaded = _urllib_gdrive_download(file_id, zip_path)
        except Exception as exc:
            print(f"[download] stdlib downloader failed ({exc}); trying gdown...", flush=True)
            downloaded = False
        if not downloaded:
            try:
                import gdown
                out = gdown.download(url, zip_path, quiet=False)
                downloaded = bool(out and os.path.exists(zip_path) and zipfile.is_zipfile(zip_path))
            except Exception as exc:
                print(f"[download] gdown attempt failed ({exc}); upgrading/installing gdown...", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "gdown"], check=True)
                import importlib
                import gdown
                importlib.reload(gdown)
                out = gdown.download(url, zip_path, quiet=False)
                downloaded = bool(out and os.path.exists(zip_path) and zipfile.is_zipfile(zip_path))

    if not downloaded:
        raise RuntimeError(f"Failed to download valid zip for Google Drive id={file_id}")
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    # Extract any nested .zip archives unpacked inside dest_dir (e.g., per-dataset zips)
    for root, dirs, files in os.walk(dest_dir):
        dirs[:] = [x for x in dirs if x not in (".git", "_downloads")]
        for fn in files:
            if fn.endswith(".zip"):
                nested = os.path.join(root, fn)
                if zipfile.is_zipfile(nested):
                    stem = fn[:-4]
                    target = os.path.join(root, stem)
                    with zipfile.ZipFile(nested, "r") as nzf:
                        nzf.extractall(target)
                    print(f"[download] extracted nested {fn} -> {target}", flush=True)
    print(f"[download] extracted -> {dest_dir}", flush=True)


def _normalize_extracted_dirs(tape_dir: str) -> None:
    # Ensure dataset/cora_orig and gpt_responses/Cora are placed where loaders expect them
    for src_rel, dst_rel in [
        ("cora_orig", "dataset/cora_orig"),
        ("dataset/cora_orig/cora_orig", "dataset/cora_orig"),
    ]:
        src = os.path.join(tape_dir, src_rel)
        dst = os.path.join(tape_dir, dst_rel)
        if os.path.isdir(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)

    if not _has_gpt_responses(tape_dir):
        found_dir = _find_gpt_dir(tape_dir)
        if found_dir is not None:
            target = os.path.join(tape_dir, "gpt_responses", "Cora")
            if os.path.abspath(found_dir) != os.path.abspath(target):
                os.makedirs(target, exist_ok=True)
                copied = 0
                for fn in os.listdir(found_dir):
                    sp = os.path.join(found_dir, fn)
                    if not os.path.isfile(sp):
                        continue
                    out_name = f"{fn}.json" if fn.isdigit() else fn
                    dp = os.path.join(target, out_name)
                    if not os.path.exists(dp):
                        shutil.copy2(sp, dp)
                        copied += 1
                print(f"[download] normalized {copied} GPT files from {found_dir} -> {target}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape_dir", default="./data/cora_llm/TAPE")
    args = p.parse_args()

    tape_dir = os.path.abspath(args.tape_dir)
    if not os.path.isdir(tape_dir):
        os.makedirs(os.path.dirname(tape_dir), exist_ok=True)
        print(f"[download] cloning {TAPE_REPO_URL} -> {tape_dir}", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", TAPE_REPO_URL, tape_dir], check=True)

    _purge_stale_non_cora_gpt(tape_dir)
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
            with open(readme, encoding="utf-8", errors="replace") as rf:
                drive_lines = [ln.strip() for ln in rf if "drive.google.com" in ln.lower()]
            raise RuntimeError(
                f"Could not find Cora gpt_responses Google Drive link in {readme}. "
                f"Set TAPE_GPT_RESPONSES_ID or download gpt_responses/Cora manually. "
                f"Drive lines in README: {drive_lines}"
            )
        _gdown_and_unzip(fid, os.path.join(tmp_zips, "gpt_responses.zip"), tape_dir)
        _normalize_extracted_dirs(tape_dir)

    if not (_has_cora_orig(tape_dir) and _has_gpt_responses(tape_dir)):
        top_entries = sorted(os.listdir(tape_dir))
        sample_tree = []
        for root, dirs, files in os.walk(tape_dir):
            dirs[:] = [x for x in sorted(dirs) if x not in (".git", "_downloads")]
            rel = os.path.relpath(root, tape_dir)
            sample_tree.append(f"{rel}: dirs={dirs[:6]}, files={sorted(files)[:5]}")
            if len(sample_tree) >= 12:
                break
        raise RuntimeError(
            f"TAPE download incomplete under {tape_dir}: "
            f"cora_orig={_has_cora_orig(tape_dir)}, gpt_responses={_has_gpt_responses(tape_dir)} | "
            f"top={top_entries} | tree={sample_tree}"
        )
    print(f"[download] TAPE Cora raw text + GPT responses ready at {tape_dir}", flush=True)


if __name__ == "__main__":
    main()
