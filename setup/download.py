"""Fetch the models and programs assetwright needs, each checked against its SHA-256 in files.txt.

    python setup/download.py <folder> [group ...]      groups: programs z-image trellis rig creature sound

Run it again after a broken download: finished files are kept and half-finished ones continue.
Standard library only, so it runs before anything else is installed.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

LIST = Path(__file__).with_name("files.txt")
AT_ONCE = 4
TRIES = 5


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url: str, partial: Path) -> None:
    """Download to `partial`, continuing from what it already holds."""
    start = partial.stat().st_size if partial.is_file() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "python-download"})
    if start:
        request.add_header("Range", f"bytes={start}-")
    try:
        with (urllib.request.urlopen(request, timeout=60) as reply,
              partial.open("ab" if reply.status == 206 else "wb") as stream):
            left = int(reply.headers.get("Content-Length", 0))
            while block := reply.read(1 << 20):
                stream.write(block)
                left -= len(block)
        if left > 0:
            raise ConnectionError("the connection closed early")
    except urllib.error.HTTPError as exc:
        if exc.code != 416:  # asked to continue past the end: it is all here
            raise


def get(target: Path, wanted: str, url: str) -> str:
    """Returns an error, or nothing when the file is in place."""
    if target.is_file():
        if sha256(target) == wanted:
            print(f"ok       {target}", flush=True)
            return ""
        return f"{target} exists but is a different file; move it away and run this again"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    problem = ""
    for attempt in range(TRIES):
        if attempt:
            time.sleep(5 * attempt)
        try:
            fetch(url, partial)
        except (OSError, HTTPException) as exc:  # the next try continues
            problem = str(exc)
            continue
        if (found := sha256(partial)) == wanted:
            partial.replace(target)
            print(f"fetched  {target}", flush=True)
            return ""
        problem = f"checksum is {found}, expected {wanted}"
        partial.unlink()
    return f"{url}: {problem}"


def main() -> None:
    lines = [line.split() for line in LIST.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    groups = list(dict.fromkeys(line[0] for line in lines))
    if len(sys.argv) < 2 or (unknown := set(sys.argv[2:]) - set(groups)):
        sys.exit(f"usage: download.py <folder> [{' | '.join(groups)} ...]"
                 + (f"\nunknown: {sorted(unknown)}" if len(sys.argv) > 1 else ""))
    folder, wanted = Path(sys.argv[1]).resolve(), sys.argv[2:] or groups
    chosen = [(folder / path, checksum, url) for group, checksum, path, url in lines if group in wanted]
    print(f"{len(chosen)} files into {folder}", flush=True)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        problems = [text for text in pool.map(lambda job: get(*job), chosen) if text]
    if problems:
        sys.exit("\n".join(["", "NOT finished:", *problems]))
    print("all files are here and correct")


if __name__ == "__main__":
    main()
