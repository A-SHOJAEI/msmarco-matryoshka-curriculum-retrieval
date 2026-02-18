from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import numpy as np
import requests
import torch
from tqdm import tqdm


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only keeps training running if a deterministic kernel is unavailable
        torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _infer_filename_from_url(url: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name
    if not name:
        raise ValueError(f"Could not infer filename from URL: {url}")
    return name


def download_file(url: str, out_dir: str | Path, timeout_s: int = 60, retries: int = 3) -> Path:
    out_dir = ensure_dir(out_dir)
    filename = _infer_filename_from_url(url)
    destination = out_dir / filename
    temp_path = out_dir / f"{filename}.part"

    if destination.exists():
        return destination

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout_s) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with temp_path.open("wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=f"download:{filename}",
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        pbar.update(len(chunk))
            temp_path.replace(destination)
            return destination
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if temp_path.exists():
                temp_path.unlink()
            if attempt < retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Failed to download {url}: {last_err}")


def fetch_remote_text(url: str, timeout_s: int = 20) -> str | None:
    try:
        resp = requests.get(url, timeout=timeout_s)
        if resp.status_code != 200:
            return None
        return resp.text
    except Exception:  # noqa: BLE001
        return None


def parse_checksum_payload(payload: str, filename: str) -> str | None:
    """
    Accepts common formats:
    - '<hex>  filename'
    - '<hex> *filename'
    - '<hex>'
    """
    lines = [line.strip() for line in payload.splitlines() if line.strip()]
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        candidate = parts[0].lower()
        if len(candidate) in (32, 64) and all(c in "0123456789abcdef" for c in candidate):
            if len(parts) == 1:
                return candidate
            if len(parts) >= 2:
                ref_name = parts[-1].lstrip("*")
                if Path(ref_name).name == filename:
                    return candidate
    return None


def verify_file_checksum(
    path: str | Path,
    expected_sha256: str | None = None,
    expected_md5: str | None = None,
) -> tuple[bool, dict[str, str]]:
    path = Path(path)
    computed = {
        "sha256": sha256_file(path),
        "md5": md5_file(path),
    }
    ok = True
    if expected_sha256:
        ok = ok and (computed["sha256"].lower() == expected_sha256.lower())
    if expected_md5:
        ok = ok and (computed["md5"].lower() == expected_md5.lower())
    return ok, computed


def discover_remote_checksums(url: str) -> tuple[str | None, str | None]:
    """
    Tries common sidecar patterns. Returns (sha256, md5).
    """
    basename = Path(urlparse(url).path).name

    sha_candidates = [
        f"{url}.sha256",
        f"{url}.sha256sum",
        f"{url}.sha256.txt",
    ]
    md5_candidates = [
        f"{url}.md5",
        f"{url}.md5sum",
        f"{url}.md5.txt",
    ]

    found_sha = None
    for candidate in sha_candidates:
        payload = fetch_remote_text(candidate)
        if not payload:
            continue
        parsed = parse_checksum_payload(payload, basename)
        if parsed and len(parsed) == 64:
            found_sha = parsed
            break

    found_md5 = None
    for candidate in md5_candidates:
        payload = fetch_remote_text(candidate)
        if not payload:
            continue
        parsed = parse_checksum_payload(payload, basename)
        if parsed and len(parsed) == 32:
            found_md5 = parsed
            break

    return found_sha, found_md5


def safe_extract_tar(tar_path: str | Path, out_dir: str | Path) -> None:
    """Extract tar safely, preventing path traversal."""
    tar_path = Path(tar_path)
    out_dir = ensure_dir(out_dir)

    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = out_dir / m.name
            if not str(target.resolve()).startswith(str(out_dir.resolve())):
                raise RuntimeError(f"Unsafe tar path detected: {m.name}")
        tf.extractall(out_dir)


def atomic_write_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(obj, tmp, indent=2, sort_keys=True)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def atomic_write_text(text: str, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def stable_sample_indices(n: int, k: int, seed: int) -> np.ndarray:
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=k, replace=False)
    idx.sort()
    return idx


def file_fingerprint(paths: Iterable[str | Path]) -> dict[str, str]:
    fp: dict[str, str] = {}
    for p in paths:
        path = Path(p)
        if path.exists() and path.is_file():
            fp[str(path)] = sha256_file(path)
    return fp


def reset_dir(path: str | Path) -> None:
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
