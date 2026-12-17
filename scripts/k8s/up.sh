#!/usr/bin/env bash
# The one command: make k8s-up. From a clean clone (after `make setup` and `make data`):
# starts Minikube, builds the images (tag = commit), deploys every component, registers the
# model and builds the retrieval index if the cluster has none yet, and answers smoke requests.
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/k8s/env.sh
START=$(date +%s)
step() { echo; echo "== [$(( $(date +%s) - START ))s] $*"; }
trap 'rc=$?; stop_forwards; exit $rc' EXIT

for tool in minikube kubectl docker uv nc; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool (README, 'Serving on Minikube')"; exit 1; }
done
[ -f .env ] || cp .env.example .env
[ -d data/raw/sample ] || { echo "data/raw/sample missing: run 'make data' first"; exit 1; }

step "Minikube (profile $PROFILE)"
if ! minikube -p "$PROFILE" status >/dev/null 2>&1; then
  minikube start -p "$PROFILE" --driver=docker --kubernetes-version=v1.30.0 \
    --memory="${MINIKUBE_MEMORY:-6144}" --cpus="${MINIKUBE_CPUS:-4}"
fi

step "Images, tag $TAG"
scripts/k8s/build.sh

step "Namespace, config and secrets"
kubectl --context "$PROFILE" apply -f k8s/00-namespace.yaml
cm() { $K create configmap "$@" --dry-run=client -o yaml | $K apply -f -; }
cm postgres-init --from-file=init.sh=docker/postgres/init.sh
cm prometheus-config --from-file=monitoring/prometheus/prometheus.yml \
  --from-file=monitoring/prometheus/rules.yml
cm grafana-provisioning --from-file=monitoring/grafana/datasource.yml \
  --from-file=monitoring/grafana/dashboards.yml
cm grafana-dashboards --from-file=courtcls.json=monitoring/grafana/courtcls.json
uv run python scripts/k8s/secrets.py | $K apply -f -

step "Deploy every component"
for f in k8s/*.yaml; do sed "s/\${TAG}/$TAG/g" "$f" | kubectl --context "$PROFILE" apply -f -; done
# Mounted ConfigMaps and Secrets are not reread by a running pod: restart the ones that read them.
$K rollout restart deploy/alertmanager deploy/prometheus deploy/grafana >/dev/null
# An uncommitted build keeps the same "-dirty" tag, so Kubernetes sees no change: restart.
if [[ "$TAG" == *-dirty ]]; then
  $K rollout restart deploy/category-api deploy/rag-api deploy/agent-api \
    deploy/retrain-trigger >/dev/null
fi
$K rollout status deploy/postgres --timeout=300s
$K rollout status deploy/mlflow --timeout=300s
$K exec deploy/postgres -- psql -q -U postgres -d warehouse -c "CREATE EXTENSION IF NOT EXISTS vector"

step "Registry and index (only what is missing)"
forward mlflow "$PORT_MLFLOW" 5000
forward postgres "$PORT_POSTGRES" 5432
export MLFLOW_TRACKING_URI="http://localhost:$PORT_MLFLOW"
export WAREHOUSE_URL="postgresql+psycopg2://warehouse:${APP_DB_PASSWORD:-$(grep ^APP_DB_PASSWORD .env | cut -d= -f2)}@localhost:$PORT_POSTGRES/warehouse"
if uv run python -c "
from mlflow.tracking import MlflowClient; from courtcls.config import MODEL_NAME, CHAMPION
MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION)" >/dev/null 2>&1; then
  echo "registry has ua-court-classifier@champion: not training"
else
  echo "no champion in the cluster's registry: training and registering (~4 min)"
  uv run python -m courtcls.training.train --source files --register --out reports/k8s-train.json
fi
if uv run --group rag python -c "
import sys; from pathlib import Path
from courtcls.config import RetrievalConfig; from courtcls.data import pipeline
from courtcls.llm.rag import connect, index_info, index_key
con = connect(); sys.exit(index_info(con, index_key(RetrievalConfig(), pipeline.data_version(Path.cwd()))) is None)
" 2>/dev/null; then
  echo "retrieval index exists: not rebuilding"
else
  echo "building the retrieval index (~3 min)"
  uv run --group rag python -m courtcls.llm.rag --source files
fi

step "Wait for every service to be ready"
for d in category-api rag-api agent-api retrain-trigger pushgateway prometheus alertmanager grafana; do
  $K rollout status "deploy/$d" --timeout=600s
done

step "Smoke requests"
forward category-api 18000 8000
curl -fsS "localhost:18000/health/ready"; echo
curl -fsS -X POST "localhost:18000/v1/suggest" -H "Content-Type: application/json" -d '{
  "claim_text": "ОСОБА_1 звернувся до суду з позовом до Головного управління Пенсійного фонду України в Київській області, в якому просить визнати протиправною відмову у перерахунку пенсії",
  "court_code": "2670", "request_id": "smoke-test"}'; echo
if [ -n "$(grep '^OPENAI_API_KEY=.' .env || true)" ]; then
  forward rag-api 18001 8001
  curl -fsS -X POST "localhost:18001/v1/ask" -H "Content-Type: application/json" \
    -d '{"question": "Чи можна оскаржити відмову пенсійного фонду у перерахунку пенсії?"}' \
    | head -c 600; echo
  forward agent-api 18002 8002
  curl -fsS "localhost:18002/api/status" | head -c 300; echo
fi

step "Cluster state"
$K get pods,svc
echo
echo "Up in $(( $(date +%s) - START )) s, image tag $TAG. Open the UIs: make k8s-forward (console: http://localhost:$PORT_AGENT)"
