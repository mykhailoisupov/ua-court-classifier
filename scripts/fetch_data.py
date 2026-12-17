"""Get the raw sample into data/raw/sample, verified against the DVC hash in data/raw/sample.dvc.

First `dvc pull` from the project's remote (MinIO). If that remote does not hold the data (a fresh
clone with a new, empty MinIO), the public copy on the GitHub release is used instead: the DVC
manifest is checked against the data version, every file against the manifest, and both go into
the DVC cache exactly where `dvc pull` would put them. The data is then pushed to the remote, so
`make reproduce` (which pulls it into a clean checkout) works too.
"""

import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from courtcls.config import DVC_FILE, SAMPLE_DIR
from courtcls.data import pipeline

RELEASE = "https://github.com/mykhailoisupov/ua-court-classifier/releases/download/data-sample-v1"
CACHE = Path(".dvc/cache/files/md5")


def dvc(*args: str, timeout: int = 180) -> bool:
    try:
        return subprocess.run(["dvc", *args], timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        print(f"dvc {' '.join(args)} timed out after {timeout} s")
        return False


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def cache_path(md5: str, suffix: str = "") -> Path:
    return CACHE / md5[:2] / f"{md5[2:]}{suffix}"


def put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def from_release(version: str) -> None:
    digest = version.removesuffix(".dir")
    manifest = get(f"{RELEASE}/{digest}.dir")
    if hashlib.md5(manifest).hexdigest() != digest:
        raise SystemExit(f"the release's manifest does not match data version {version}")
    put(cache_path(digest, ".dir"), manifest)
    for entry in json.loads(manifest):
        target = SAMPLE_DIR / entry["relpath"]
        if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == entry["md5"]:
            data = target.read_bytes()
        else:
            data = get(f"{RELEASE}/{entry['md5']}")
            if hashlib.md5(data).hexdigest() != entry["md5"]:
                raise SystemExit(f"{entry['relpath']}: download does not match its md5")
            put(target, data)
        put(cache_path(entry["md5"]), data)
        print(f"  {entry['relpath']}  md5 {entry['md5']}  ok")


def main() -> None:
    version = pipeline.data_version(Path.cwd())
    print(f"data version {version} ({DVC_FILE})")
    if dvc("pull", str(DVC_FILE)):
        print("pulled from the DVC remote")
        return
    print(f"the DVC remote does not have it: downloading the public copy from {RELEASE}")
    from_release(version)
    if not dvc("status", str(DVC_FILE)):
        raise SystemExit("dvc status failed after the download")
    if dvc("push", str(DVC_FILE)):
        print("pushed to the DVC remote, so `make reproduce` can pull it into a clean checkout")
    else:
        print("could not push to the DVC remote (is `make up` running?); "
              "run `make data-push` later", file=sys.stderr)


if __name__ == "__main__":
    main()
