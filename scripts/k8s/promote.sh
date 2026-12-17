#!/usr/bin/env bash
# Promotion is a registry operation: make promote VERSION=2
# Moves the alias champion to VERSION, restarts category-api (same image) and shows the version
# the prediction endpoint now reports.
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/k8s/env.sh
VERSION=${1:?usage: promote.sh VERSION}
trap 'rc=$?; stop_forwards; exit $rc' EXIT
forward mlflow "$PORT_MLFLOW" 5000
MLFLOW_TRACKING_URI="http://localhost:$PORT_MLFLOW" uv run python - "$VERSION" <<'PY'
import sys
from mlflow.tracking import MlflowClient
from courtcls.config import CHAMPION, MODEL_NAME
c = MlflowClient()
before = c.get_model_version_by_alias(MODEL_NAME, CHAMPION).version
c.set_registered_model_alias(MODEL_NAME, CHAMPION, sys.argv[1])
print(f"{MODEL_NAME}@{CHAMPION}: version {before} -> {sys.argv[1]}")
PY
echo "image before: $($K get deploy/category-api -o jsonpath='{.spec.template.spec.containers[0].image}')"
$K rollout restart deploy/category-api
$K rollout status deploy/category-api --timeout=300s
# A port-forward stays bound to the pod it started on; end the ones to the old pod so the
# restart loop of `make k8s-forward` reconnects them to the new one.
pkill -f "context $PROFILE -n $NS port-forward svc/category-api" 2>/dev/null || true
echo "image after:  $($K get deploy/category-api -o jsonpath='{.spec.template.spec.containers[0].image}')"
forward category-api 18000 8000
curl -fsS -X POST localhost:18000/v1/suggest -H "Content-Type: application/json" \
  -d '{"claim_text": "про визнання протиправною бездіяльності щодо перерахунку пенсії", "court_code": "2670"}' \
  | uv run python -c "import json,sys; r=json.load(sys.stdin); print('prediction endpoint reports model_version', r['model_version'])"
