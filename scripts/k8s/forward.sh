#!/usr/bin/env bash
# Every UI and service on localhost until Ctrl-C: make k8s-forward
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/k8s/env.sh
trap 'rc=$?; stop_forwards; exit $rc' EXIT
forward category-api "$PORT_API" 8000
forward rag-api "$PORT_RAG" 8001
forward agent-api "$PORT_AGENT" 8002
forward mlflow "$PORT_MLFLOW" 5000
forward grafana "$PORT_GRAFANA" 3000
forward prometheus "$PORT_PROMETHEUS" 9090
forward alertmanager "$PORT_ALERTMANAGER" 9093
forward pushgateway "$PORT_PUSHGATEWAY" 9091
cat <<TXT
console       http://localhost:$PORT_AGENT   (suggest, ask, agent, traces)
category-api  http://localhost:$PORT_API/docs
rag-api       http://localhost:$PORT_RAG/docs
MLflow        http://localhost:$PORT_MLFLOW
Grafana       http://localhost:$PORT_GRAFANA   (dashboard "ua-court-classifier: serving and drift")
Prometheus    http://localhost:$PORT_PROMETHEUS/alerts
Alertmanager  http://localhost:$PORT_ALERTMANAGER
Pushgateway   http://localhost:$PORT_PUSHGATEWAY
Ctrl-C stops the forwarding.
TXT
wait
