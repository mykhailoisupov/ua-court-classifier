# MLflow tracking server: PostgreSQL backend store; artifacts on MinIO (Docker Compose) or on a
# volume (Minikube). cryptography is pinned because newer builds exit with code 132 (illegal
# instruction) on some CPUs inside Minikube.
FROM ghcr.io/mlflow/mlflow:v3.16.1
RUN pip install --no-cache-dir psycopg2-binary boto3 "cryptography==46.0.5"
