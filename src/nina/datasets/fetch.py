"""Cached HTTP downloader for raw datasets."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from nina.datasets.registry import DatasetSpec


@dataclass(slots=True, frozen=True)
class FetchedFile:
    filename: str
    path: Path
    size_bytes: int
    sha256: str
    cached: bool


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, *, force: bool = False, timeout: int = 120) -> FetchedFile:
    """Download a URL to dest atomically unless already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return FetchedFile(
            filename=dest.name,
            path=dest,
            size_bytes=dest.stat().st_size,
            sha256=_sha256_file(dest),
            cached=True,
        )

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "nina-info-identify/0.1"})
    h = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            while chunk := resp.read(256 * 1024):
                out.write(chunk)
                h.update(chunk)
                size += len(chunk)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return FetchedFile(
        filename=dest.name,
        path=dest,
        size_bytes=size,
        sha256=h.hexdigest(),
        cached=False,
    )


def fetch_dataset(spec: DatasetSpec, raw_root: Path, *, force: bool = False) -> list[FetchedFile]:
    """Ensure all files for a dataset spec are downloaded under raw_root/<name>/."""
    target_dir = raw_root / spec.name
    fetched: list[FetchedFile] = []
    for df in spec.files:
        ff = download_file(df.url, target_dir / df.filename, force=force)
        fetched.append(ff)
    return fetched
