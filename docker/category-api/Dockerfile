# category-api, and what else runs its code: agent-api, drift-monitor, retrain, retrain-trigger.
# Built from the repository root with the image tag equal to the commit (scripts/k8s/build.sh).
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group serve --group monitor --no-install-project
COPY src ./src
COPY prompts ./prompts
COPY data/raw/sample.dvc ./data/raw/sample.dvc
COPY data/eval/agent_tasks.jsonl ./data/eval/agent_tasks.jsonl
RUN uv sync --locked --no-dev --group serve --group monitor
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
LABEL org.opencontainers.image.revision=$GIT_COMMIT
USER 1000
EXPOSE 8000
CMD ["uvicorn", "courtcls.serving.category_api:app", "--host", "0.0.0.0", "--port", "8000"]
