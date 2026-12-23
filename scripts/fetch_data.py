"""Get the raw sample into data/raw/sample, verified against the DVC hash in data/raw/sample.dvc.

First `dvc pull` from the project's remote (MinIO). If that remote does not hold the data (a fresh
clone with a new, empty MinIO), the public copy on the GitHub release of that data version is used
instead (courtcls.data.release): the DVC manifest is checked against the data version, every file
against the manifest, and both go into the DVC cache exactly where `dvc pull` would put them. The
data is then pushed to the remote, so `make reproduce` (which pulls it into a clean checkout) works
too.
"""

import subprocess
import sys
from pathlib import Path

from courtcls.config import DVC_FILE
from courtcls.data import pipeline, release


def dvc(*args: str, timeout: int = 180) -> bool:
    try:
        return subprocess.run(["dvc", *args], timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        print(f"dvc {' '.join(args)} timed out after {timeout} s")
        return False


def main() -> None:
    version = pipeline.data_version(Path.cwd())
    print(f"data version {version} ({DVC_FILE})")
    if dvc("pull", str(DVC_FILE)):
        print("pulled from the DVC remote")
        return
    print("the DVC remote does not have it: downloading the public copy")
    release.download(version)
    if not dvc("status", str(DVC_FILE)):
        raise SystemExit("dvc status failed after the download")
    if dvc("push", str(DVC_FILE)):
        print("pushed to the DVC remote, so `make reproduce` can pull it into a clean checkout")
    else:
        print("could not push to the DVC remote (is `make up` running?); "
              "run `make data-push` later", file=sys.stderr)


if __name__ == "__main__":
    main()
