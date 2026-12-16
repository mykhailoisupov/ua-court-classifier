.PHONY: setup lint analysis up down data data-push sample ingest ingest-all counts bad-batch \
	train reproduce index llm-baseline rag-questions rag-eval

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
data:
	uv run dvc pull data/raw/sample.dvc
	uv run dvc status data/raw/sample.dvc
	@grep md5 data/raw/sample.dvc

data-push:
	uv run dvc push data/raw/sample.dvc

# Rebuild the sample from data.gov.ua (needs `make analysis` first); then `dvc add` + data-push.
sample:
	uv run python -m courtcls.data.sample --per-month 500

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

# Reproduce a registered version from its lineage tags: make reproduce [VERSION=1]
reproduce:
	uv run python -m courtcls.training.training.reproduce $(if $(VERSION),--version $(VERSION))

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
