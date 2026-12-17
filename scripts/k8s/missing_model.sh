#!/usr/bin/env bash
# The health contract, tested on purpose: make k8s-missing-model
# Deploys a copy of category-api whose alias does not exist in the registry, shows that the pod
# runs but is never ready and that its Service has no endpoints (no traffic), then removes it.
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/k8s/env.sh
sed -e "s/\${TAG}/$TAG/g" -e 's/category-api/category-api-nomodel/g' -e 's/image: courtcls-category-api-nomodel/image: courtcls-category-api/' k8s/30-category-api.yaml \
  | python3 -c "
import sys; s = sys.stdin.read()
print(s.replace('envFrom: [{configMapRef: {name: courtcls-config}}]',
  'envFrom: [{configMapRef: {name: courtcls-config}}]\n          env: [{name: MODEL_ALIAS, value: does-not-exist}]'))" > /tmp/courtcls-nomodel.yaml
kubectl --context "$PROFILE" apply -f /tmp/courtcls-nomodel.yaml
echo "waiting 60 s ..."; sleep 60
echo "\$ kubectl get pods -l app=category-api-nomodel"
$K get pods -l app=category-api-nomodel
echo; echo "\$ kubectl get endpoints category-api-nomodel   (empty: the Service sends no traffic)"
$K get endpoints category-api-nomodel
echo; echo "\$ kubectl describe pod (events)"
$K describe pod -l app=category-api-nomodel | grep -E "Readiness probe failed|Ready:|Restart Count" | head -5
echo; echo "\$ kubectl logs (last lines)"
$K logs -l app=category-api-nomodel --tail=2
POD_IP=$($K get pod -l app=category-api-nomodel -o jsonpath='{.items[0].status.podIP}')
echo; echo "\$ curl the pod directly (the Service would not route to it): /health/live, /health/ready"
$K run nomodel-probe --rm -i --restart=Never --image=curlimages/curl:8.11.1 -- sh -c \
  "curl -s -w ' HTTP %{http_code}\n' http://$POD_IP:8000/health/live; curl -s -w ' HTTP %{http_code}\n' http://$POD_IP:8000/health/ready" 2>/dev/null || true
kubectl --context "$PROFILE" delete -f /tmp/courtcls-nomodel.yaml >/dev/null
echo; echo "removed category-api-nomodel"
