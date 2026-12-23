"""Reproduce a registered model version from its two lineage tags.

    make reproduce                 # the version behind alias "champion"
    make reproduce VERSION=1

1. Reads the version's tags (git_commit, data_version) and its run's test macro-F1.
2. Checks out that commit into a git worktree (.reproduce/<commit>).
3. `dvc pull` there retrieves exactly the data the commit's data/raw/sample.dvc names; when the
   DVC remote lacks it (a fresh machine), the public copy of that data version is downloaded and
   checked against it (courtcls.data.release).
4. Retrains in that checkout with features rebuilt from the pulled files (`--source files`),
   logging a new MLflow run tagged `reproduces=<version>`.
5. Passes if the new metric is within the tolerance of the registered one
   (ReproduceConfig in courtcls.config).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mlflow.tracking import MlflowClient

from courtcls.config import CHAMPION, DVC_FILE, MODEL_NAME, TrainConfig
from courtcls.data import pipeline, release


def run(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="", help="model version (default: alias champion)")
    ap.add_argument("--keep", action="store_true", help="keep the worktree afterwards")
    args = ap.parse_args()
    rep = TrainConfig().reproduce
    metric, tolerance = rep.metric, rep.tolerance

    client = MlflowClient()
    mv = (client.get_model_version(MODEL_NAME, args.version) if args.version
          else client.get_model_version_by_alias(MODEL_NAME, CHAMPION))
    commit, version = mv.tags["git_commit"], mv.tags["data_version"]
    expected = client.get_run(mv.tags["run_id"]).data.metrics[metric]
    print(f"model version {mv.version}: git_commit {commit}, data_version {version}, "
          f"{metric} {expected:.4f}")

    repo = Path.cwd()
    tree = repo / ".reproduce" / commit[:12]
    if not tree.exists():
        run(["git", "worktree", "add", "--detach", str(tree), commit], repo)
    try:
        run(["uv", "sync", "--locked", "--quiet"], tree)
        print("$ uv run dvc pull", DVC_FILE, flush=True)
        if subprocess.run(["uv", "run", "dvc", "pull", str(DVC_FILE)], cwd=tree).returncode:
            print("the DVC remote does not have it: using the public copy")
            release.download(version, tree)
        found = pipeline.data_version(tree)
        if found != version:
            sys.exit(f"commit {commit} names data {found}, the version tag says {version}")
        out = tree / "reproduce-result.json"
        # The training module as it is named in that commit (moved into courtcls.training later)
        old_layout = not (tree / "src/courtcls/training/train.py").exists()
        module = "courtcls.train" if old_layout else "courtcls.training.train"
        run(["uv", "run", "python", "-m", module, "--source", "files",
             "--reproduces", str(mv.version), "--out", str(out)], tree)
        result = json.loads(out.read_text())
    finally:
        if not args.keep:
            subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=repo)

    got = result["metrics"][metric]
    diff = abs(got - expected)
    print(f"\nregistered {metric} {expected:.4f}  reproduced {got:.4f}  |diff| {diff:.4f}  "
          f"tolerance {tolerance}  new run {result['run_id']}")
    if diff > tolerance:
        sys.exit("NOT reproduced within tolerance")
    print("reproduced within tolerance")


if __name__ == "__main__":
    main()
