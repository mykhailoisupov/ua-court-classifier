# rag-api: retrieval (embedding model on the CPU, pgvector) + an OpenAI-compatible LLM API.
# The embedding model is downloaded at build time, so the pod does not need the internet for it.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HF_HOME=/opt/hf HF_HUB_OFFLINE=0
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group serve --group rag --no-install-project
COPY src ./src
COPY prompts ./prompts
COPY data/raw/sample.dvc ./data/raw/sample.dvc
RUN uv sync --locked --no-dev --group serve --group rag \
    && python -c "from courtcls.config import RetrievalConfig as R; \
from sentence_transformers import SentenceTransformer as S; S(R().embedding_model, device='cpu')" \
    && chmod -R a+rX /opt/hf
ENV HF_HUB_OFFLINE=1
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
LABEL org.opencontainers.image.revision=$GIT_COMMIT
USER 1000
EXPOSE 8001
CMD ["uvicorn", "courtcls.serving.rag_api:app", "--host", "0.0.0.0", "--port", "8001"]
