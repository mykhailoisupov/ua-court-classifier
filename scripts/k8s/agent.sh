#!/usr/bin/env bash
# Run an agent module on the host against the services in the cluster: forwards category-api,
# rag-api and MLflow on their own ports (so `make k8s-forward` may run at the same time), then
#   scripts/k8s/agent.sh courtcls.agent "task ..." [--fault predict]      (make agent)
#   scripts/k8s/agent.sh courtcls.agent.evaluate [--temperature 1.0]      (make agent-eval)
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/k8s/env.sh
trap 'rc=$?; stop_forwards; exit $rc' EXIT
set -a; . ./.env; set +a
[ -n "${OPENAI_API_KEY:-}" ] || { echo "OPENAI_API_KEY is empty in .env"; exit 1; }
forward category-api 18100 8000
forward rag-api 18101 8001
forward mlflow 15050 5000
export CATEGORY_API_URL=http://localhost:18100 RAG_API_URL=http://localhost:18101
export MLFLOW_TRACKING_URI=http://localhost:15050
module=$1; shift
uv run python -m "$module" "$@"
