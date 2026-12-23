"""The public copies of the raw sample, one GitHub release per data version.

Each release holds the DVC manifest of its data version (`<md5>.dir`) and every file named by its
md5, so a copy can be checked against the data version without trusting the download. The release
that holds a data version is found by asking each one for its manifest.
"""

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

from courtcls.config import SAMPLE_DIR

REPO = "https://github.com/mykhailoisupov/ua-court-classifier/releases/download"
RELEASES = ("data-sample-v2", "data-sample-v1")     # newest first
CACHE = Path(".dvc/cache/files/md5")


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def cache_path(root: Path, md5: str, suffix: str = "") -> Path:
    return root / CACHE / md5[:2] / f"{md5[2:]}{suffix}"


def put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def manifest(version: str) -> tuple[str, bytes]:
    """(release url, manifest bytes) of the release that holds this data version."""
    digest = version.removesuffix(".dir")
    for tag in RELEASES:
        url = f"{REPO}/{tag}"
        try:
            data = get(f"{url}/{digest}.dir")
        except urllib.error.HTTPError as err:
            if err.code == 404:
                continue
            raise
        if hashlib.md5(data).hexdigest() != digest:
            raise SystemExit(f"{tag}: the manifest does not match data version {version}")
        return url, data
    raise SystemExit(f"no public release holds data version {version} (tried {RELEASES})")


def download(version: str, root: Path = Path(".")) -> None:
    """Write the files of `version` to root/data/raw/sample and into root's DVC cache, exactly
    where `dvc pull` would put them, each checked against the manifest."""
    url, data = manifest(version)
    print(f"public copy: {url}")
    digest = version.removesuffix(".dir")
    put(cache_path(root, digest, ".dir"), data)
    entries = json.loads(data)
    wanted = {e["relpath"] for e in entries}
    for stale in (root / SAMPLE_DIR).glob("month=*.parquet"):
        if stale.name not in wanted:
            stale.unlink()
    for entry in entries:
        target = root / SAMPLE_DIR / entry["relpath"]
        if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == entry["md5"]:
            body = target.read_bytes()
        else:
            body = get(f"{url}/{entry['md5']}")
            if hashlib.md5(body).hexdigest() != entry["md5"]:
                raise SystemExit(f"{entry['relpath']}: download does not match its md5")
            put(target, body)
        put(cache_path(root, entry["md5"]), body)
        print(f"  {entry['relpath']}  md5 {entry['md5']}  ok")
