"""Kubernetes Secrets from .env, written to stdout for `kubectl apply -f -` (never printed).

courtcls-secrets: database passwords and the LLM API key. alertmanager-config: Alertmanager's
config rendered from monitoring/alertmanager/alertmanager.yml.tmpl with TELEGRAM_CHAT_ID, and the
bot token as a separate file. Without TELEGRAM_* the alerts go to a receiver that drops them.
"""

import base64
import json
import sys
from pathlib import Path
from string import Template


def env(path: str = ".env") -> dict[str, str]:
    out = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def secret(name: str, data: dict[str, str]) -> dict:
    return {"apiVersion": "v1", "kind": "Secret", "type": "Opaque",
            "metadata": {"name": name, "namespace": "courtcls"},
            "data": {k: base64.b64encode(v.encode()).decode() for k, v in data.items()}}


def main() -> None:
    e = env()
    app = secret("courtcls-secrets", {k: e.get(k, "") for k in (
        "POSTGRES_PASSWORD", "APP_DB_PASSWORD", "OPENAI_API_KEY")})
    token, chat = e.get("TELEGRAM_BOT_TOKEN", ""), e.get("TELEGRAM_CHAT_ID", "")
    config = Template(Path("monitoring/alertmanager/alertmanager.yml.tmpl").read_text())
    if token and chat:
        rendered = config.safe_substitute(TELEGRAM_CHAT_ID=chat)
    else:  # no channel yet: keep the routes, drop what would go to Telegram
        rendered = config.safe_substitute(TELEGRAM_CHAT_ID="0").split("  - name: telegram")[0] + (
            "  - name: telegram\n  - name: retrain-trigger\n    webhook_configs:\n"
            "      - url: http://retrain-trigger:8080/alert\n        send_resolved: false\n")
        print("WARNING: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not in .env: alerts reach no one",
              file=sys.stderr)
    am = secret("alertmanager-config", {"alertmanager.yml": rendered,
                                        "telegram-token": token or "unset"})
    print(json.dumps({"apiVersion": "v1", "kind": "List", "items": [app, am]}))


if __name__ == "__main__":
    main()
