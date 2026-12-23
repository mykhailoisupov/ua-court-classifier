.PHONY: setup lint test analysis up down data data-push sample ingest ingest-all counts bad-batch \
	train search reproduce index llm-baseline rag-questions rag-eval \
	k8s-up k8s-build k8s-forward k8s-status k8s-dashboard k8s-stop k8s-delete k8s-missing-model promote replay \
	drift-now drift-threshold telegram-chat-id agent agent-eval agent-compare

# Credentials and client settings (copied from .env.example by `make up`).
-include .env
export

MONTHS := 2021-01 2021-02 2021-03 2021-04 2021-05 2021-06 2021-07 2021-08 2021-09 2021-10 \
	2021-11 2021-12 2022-01 2022-02
COMPOSE := docker compose

# Install the pinned environment from uv.lock and the git pre-commit hook.
setup:
	uv sync --locked
	uv run pre-commit install

# Run the linter; CI and the pre-commit hook run exactly this.
lint:
	uv run ruff check .

# Unit tests: offline, no data files and no services (the serve group brings FastAPI).
test:
	uv run --group serve pytest -q

# Reproduce the data figures in docs/design.md (~1 GB download, see analysis/README.md).
analysis:
	uv run python analysis/download_snapshots.py --years 2021 2022 2023
	uv run python analysis/case_stats.py --years 2021 2022 2023
	uv run python analysis/ruling_sample.py --per-year 100

.env:
	cp .env.example .env

# Start MinIO, PostgreSQL, Airflow and MLflow; wait until MLflow and Airflow answer.
up: .env
	$(COMPOSE) up -d --build
	uv run python scripts/wait_healthy.py

down:
	$(COMPOSE) down

# Retrieve the versioned raw sample from the DVC remote and verify it against data/raw/sample.dvc.
# The raw sample: dvc pull, or the public copy on the GitHub release if the remote is empty.
data:
	uv run python scripts/fetch_data.py
	uv run dvc status data/raw/sample.dvc
	@grep md5 data/raw/sample.dvc

data-push:
	uv run dvc push data/raw/sample.dvc

# Rebuild the sample from data.gov.ua (needs `make analysis` first); then `dvc add` + data-push.
# The base sample (500 a month, versions 1-3) and the top-up to 2,000 that keeps it unchanged
sample:
	uv run python -m courtcls.data.sample --per-month 500
	uv run python -m courtcls.data.sample --per-month 2000 --keep data/raw/sample

# Run ingest_monthly for one month: make ingest MONTH=2021-06 [SOURCE=data/broken]
ingest:
	uv run python scripts/run_month.py $(MONTH) $(if $(SOURCE),--source $(SOURCE))

ingest-all:
	for m in $(MONTHS); do uv run python scripts/run_month.py $$m || exit 1; done

# Row counts of one batch in the clean layer and the feature table: make counts MONTH=2021-06
counts:
	uv run python scripts/counts.py $(MONTH)

# Break one batch on purpose and run it: the quality gate must fail (README, "Quality gate").
bad-batch:
	uv run python -m courtcls.data.broken --month 2021-06
	-uv run python scripts/run_month.py 2021-06 --source data/broken

# Train the rule baseline and the model on the feature table, register it with alias champion.
train:
	uv run python -m courtcls.training.train --register --out reports/train-result.json

# Compare candidate models on validation (CPU/MPS, no API cost), logged to MLflow:
# make search [ARGS="--only svm,cnb"]; then score the chosen one once on test: ARGS="--final NAME"
search:
	uv run --group rag python -m courtcls.training.search $(ARGS)

# Reproduce a registered version from its lineage tags: make reproduce [VERSION=1]
reproduce:
	uv run python -m courtcls.training.reproduce $(if $(VERSION),--version $(VERSION))

# LLM component. The index commands need the rag dependency group (sentence-transformers, CPU).
RAG := uv run --group rag python -m

# Rebuild the retrieval index from the corpus and print its document and chunk counts.
# One setting changed: make index ARGS="--chunk-size 400"
index:
	$(COMPOSE) exec -T postgres psql -q -U $(POSTGRES_USER) -d warehouse \
		-c "CREATE EXTENSION IF NOT EXISTS vector"
	$(RAG) courtcls.llm.rag $(ARGS)

# The model's task done by the LLM, zero-shot, logged next to the trained model: [ARGS="--limit 50"]
llm-baseline:
	uv run python -m courtcls.llm.baseline --out reports/llm-baseline.json $(ARGS)

# Write the retrieval evaluation set (data/eval/rag_questions.jsonl); read it before committing.
rag-questions:
	$(RAG) courtcls.llm.rag_questions

# Retrieval and answer metrics on the evaluation set, one MLflow run: [ARGS="--chunk-size 400"]
rag-eval:
	$(RAG) courtcls.llm.rag_eval $(ARGS)

# Serving on Minikube. Needs minikube and kubectl (README, "Serving on Minikube") and `make data`.
PROFILE := $(or $(MINIKUBE_PROFILE),courtcls)
# Docker Desktop installs kubectl here, outside the default PATH
export PATH := $(PATH):$(HOME)/.docker/bin
K8S := kubectl --context $(PROFILE) -n courtcls

# The one command: cluster, images (tag = commit), every component, model + index, smoke requests.
k8s-up:
	scripts/k8s/up.sh

k8s-build:
	scripts/k8s/build.sh

# category-api :8000, rag-api :8001, MLflow :5050, Grafana :3000, Prometheus :9090 ... until Ctrl-C
k8s-forward:
	scripts/k8s/forward.sh

k8s-dashboard:  ## the Kubernetes web UI (pods, jobs, logs) in the browser
	minikube -p $(PROFILE) dashboard

k8s-status:
	$(K8S) get pods,svc,cronjobs,jobs

# Stop the cluster, state kept (`make k8s-up` starts it again); k8s-delete removes the cluster.
k8s-stop:
	minikube -p $(PROFILE) stop

k8s-delete:
	minikube -p $(PROFILE) delete

# The health contract on purpose: a copy of category-api whose model alias does not exist.
k8s-missing-model:
	scripts/k8s/missing_model.sh | tee docs/evidence/missing-model.txt

# Move the alias champion to VERSION, restart category-api, no rebuild: make promote VERSION=2
promote:
	scripts/k8s/promote.sh $(VERSION)

# Held-out cases through category-api (needs make k8s-forward): make replay ARGS="--shift mix"
replay:
	uv run python -m courtcls.monitoring.replay $(ARGS)

# Run the drift job now instead of waiting for the next 10-minute slot, and print its result.
drift-now:
	$(K8S) create job --from=cronjob/drift-monitor drift-now-$$(date +%s)
	$(K8S) wait --for=condition=complete --timeout=300s \
		$$($(K8S) get jobs -o name --sort-by=.metadata.creationTimestamp | grep drift-now | tail -1)
	$(K8S) logs --tail=2 $$($(K8S) get jobs -o name --sort-by=.metadata.creationTimestamp \
		| grep drift-now | tail -1)

# The chat id for TELEGRAM_CHAT_ID: message the bot once, then run this (prints ids, not the token).
telegram-chat-id:
	@uv run python -c "import json, urllib.request; \
	r = json.load(urllib.request.urlopen('https://api.telegram.org/bot$(TELEGRAM_BOT_TOKEN)/getUpdates')); \
	print({u['message']['chat']['id']: u['message']['chat'].get('username') for u in r['result'] if 'message' in u} or 'no messages yet: write to the bot first')"

# How the drift metric behaves on held-out windows, with and without the shift (README, "Drift").
drift-threshold:
	uv run --group monitor python scripts/drift_threshold.py

# The agent (needs the cluster up and OPENAI_API_KEY): one run, printed with its trace file.
#   make agent TASK="Знайди попередні рішення про перерахунок пенсії" [ARGS="--fault predict"]
agent:
	scripts/k8s/agent.sh courtcls.agent "$(TASK)" $(ARGS)

# One evaluation pass over data/eval/agent_tasks.jsonl (14 tasks, ~$0.006), logged to the
# cluster's MLflow (experiment ua-court-agent): [ARGS="--temperature 1.0"]
agent-eval:
	scripts/k8s/agent.sh courtcls.agent.evaluate $(ARGS)

# The latest evaluation passes side by side (no API calls): [ARGS="<pass id> <pass id>"]
agent-compare:
	uv run python -m courtcls.agent.evaluate --compare $(ARGS)
