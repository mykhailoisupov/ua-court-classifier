"""Wait until the MLflow server and the Airflow API answer (used by `make up`)."""

import sys
import time
import urllib.request

SERVICES = {"MLflow": "http://localhost:5001/health",
            "Airflow": "http://localhost:8080/api/v2/monitor/health"}

deadline = time.time() + 600
for name, url in SERVICES.items():
    while True:
        try:
            urllib.request.urlopen(url, timeout=5)
            print(f"{name} is up: {url}")
            break
        except OSError:
            if time.time() > deadline:
                sys.exit(f"{name} did not come up: {url} (see `docker compose logs`)")
            time.sleep(5)
