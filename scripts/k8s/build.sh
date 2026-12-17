#!/usr/bin/env bash
# Build the images inside Minikube's Docker, tagged with the commit: make k8s-build
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/k8s/env.sh
eval "$(minikube -p "$PROFILE" docker-env)"
COMMIT=$(git rev-parse HEAD)
docker build -t "courtcls-category-api:$TAG" --build-arg "GIT_COMMIT=$COMMIT" \
  -f docker/category-api/Dockerfile .
docker build -t "courtcls-rag-api:$TAG" --build-arg "GIT_COMMIT=$COMMIT" -f docker/rag-api/Dockerfile .
docker build -t courtcls-mlflow:3.16.1 docker/mlflow
docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}' | grep courtcls
