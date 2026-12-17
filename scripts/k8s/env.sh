# Shared by the scripts in scripts/k8s: the Minikube profile, kubectl for it, the image tag.
export PATH="$HOME/.docker/bin:$PATH"
PROFILE=${MINIKUBE_PROFILE:-courtcls}
NS=courtcls
K="kubectl --context $PROFILE -n $NS"
# The image tag is the commit; a working tree with uncommitted changes gets "-dirty".
TAG=$(git rev-parse --short=12 HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then TAG="$TAG-dirty"; fi
# Host ports of `make k8s-forward` (chosen not to collide with the Docker Compose stack)
PORT_API=8000 PORT_RAG=8001 PORT_AGENT=8002 PORT_MLFLOW=5050 PORT_GRAFANA=3000 PORT_PROMETHEUS=9090
PORT_ALERTMANAGER=9093 PORT_PUSHGATEWAY=9091 PORT_POSTGRES=5434
# Port-forward in the background until the script exits. kubectl port-forward drops now and then
# ("lost connection to pod" on a broken pipe), so each forward is a loop that starts it again
# (`|| true`: under `set -e` the loop would otherwise end with the first failure).
forward() {  # forward <service> <local port> <remote port>
  while true; do $K port-forward "svc/$1" "$2:$3" >/dev/null 2>&1 || true; sleep 1; done &
  FORWARDS="${FORWARDS:-} $!"
  for _ in $(seq 30); do nc -z localhost "$2" 2>/dev/null && return 0; sleep 1; done
  echo "port-forward to $1 failed"; return 1
}
# Stop each loop and its running kubectl (found before the loop dies, or it would be orphaned).
stop_forwards() {
  for p in ${FORWARDS:-}; do
    kids=$(pgrep -P "$p" || true)
    kill "$p" $kids 2>/dev/null || true
    wait "$p" 2>/dev/null || true
  done
}
