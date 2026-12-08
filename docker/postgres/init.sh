#!/bin/sh
# One PostgreSQL 16 for three databases: Airflow metadata, MLflow backend store, the warehouse.
set -e
for db in airflow mlflow warehouse; do
  psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" <<SQL
CREATE USER $db PASSWORD '$APP_DB_PASSWORD';
CREATE DATABASE $db OWNER $db;
SQL
done
