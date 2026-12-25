#!/usr/bin/env python3
"""Download ModelScope Git LFS pointer images with checksum verification."""

from __future__ import annotations

import argparse
import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
THREAD_LOCAL = threading.local()


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=project_dir / "SmokeDataset")
    parser.add_argument("--repo", default="heart6/smokeDateset")
    parser.add_argument("--revision", default="master")
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def get_session() -> requests.Session:
    if not hasattr(THREAD_LOCAL, "session"):
        session = requests.Session()
        retries = Retry(
            total=3,
            connect=3,
            read=3,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        session.mount("https://", HTTPAdapter(max_retries=retries))
        THREAD_LOCAL.session = session
    return THREAD_LOCAL.session


def parse_pointer(path: Path) -> tuple[str, int] | None:
    with path.open("rb") as file:
        if file.read(len(LFS_POINTER_PREFIX)) != LFS_POINTER_PREFIX.encode("ascii"):
            return None
    content = path.read_text(encoding="utf-8")
    fields = dict(line.split(" ", 1) for line in content.splitlines()[1:] if " " in line)
    oid = fields["oid"]
    if not oid.startswith("sha256:"):
        raise ValueError(f"Unsupported object ID in {path}: {oid}")
    return oid.removeprefix("sha256:"), int(fields["size"])


def download_pointer(path: Path, dataset: Path, repo: str, revision: str) -> str:
    pointer = parse_pointer(path)
    if pointer is None:
        return "skipped"
    expected_sha256, expected_size = pointer
    relative_path = path.relative_to(dataset)
    url = (
        f"https://modelscope.cn/datasets/{repo}/resolve/{revision}/"
        f"{quote(relative_path.as_posix(), safe='/')}"
    )
    temporary_path = path.with_suffix(path.suffix + ".download")
    digest = hashlib.sha256()
    downloaded_size = 0

    try:
        with get_session().get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 128):
                    if not chunk:
                        continue
                    file.write(chunk)
                    digest.update(chunk)
                    downloaded_size += len(chunk)

        if downloaded_size != expected_size:
            raise ValueError(f"size mismatch: expected {expected_size}, got {downloaded_size}")
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}")
        os.replace(temporary_path, path)
        return "downloaded"
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    args = parse_args()
    dataset = args.dataset.expanduser().resolve()
    images = sorted(
        path for path in dataset.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    pointers = [path for path in images if parse_pointer(path) is not None]
    print(f"Found {len(pointers)} LFS pointer images; downloading with {args.workers} workers.")

    downloaded = 0
    failures: list[tuple[Path, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_pointer, path, dataset, args.repo, args.revision): path
            for path in pointers
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            try:
                if future.result() == "downloaded":
                    downloaded += 1
            except Exception as error:
                failures.append((path, str(error)))
            if completed % 100 == 0 or completed == len(pointers):
                print(f"Progress: {completed}/{len(pointers)}; failed={len(failures)}")

    print(f"Downloaded and verified: {downloaded}; failed: {len(failures)}")
    for path, error in failures[:20]:
        print(f"FAILED {path.relative_to(dataset)}: {error}")
    if failures:
        raise SystemExit(f"{len(failures)} image(s) could not be downloaded; rerun to retry them.")


if __name__ == "__main__":
    main()
