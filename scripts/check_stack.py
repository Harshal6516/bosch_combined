"""After a start or restart: is every part answering, and is the data still there?
    python scripts/check_stack.py          # exit code 1 if anything is down
"""
import base64
import json
import os
import socket
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
from llm_client import load_env  # noqa: E402

load_env()


def get(url, user=None, password=None):
    headers = {}
    if password:
        headers["Authorization"] = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as r:
        return json.loads(r.read() or b"{}")


def documents(index):
    n = get(f"http://127.0.0.1:9200/{index}/_count", "logpulse_reader", os.environ.get("LOGPULSE_READER_PASSWORD"))["count"]
    assert n > 0, "index is empty: run python pipeline/indexer.py"
    return f"{n:,} documents"


def kafka():
    with socket.create_connection(("127.0.0.1", 9092), timeout=5):
        return "port open"


def model():
    names = [m["name"] for m in get(os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/tags")["models"]]
    wanted = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    assert wanted in names, f"{wanted} is not pulled (the Advisor falls back to rules)"
    return wanted


CHECKS = [
    ("app", lambda: get("http://127.0.0.1:8000/healthz") and "answering"),
    ("kafka", kafka),
    ("elasticsearch logs", lambda: documents("logs")),
    ("elasticsearch findings", lambda: documents("findings")),
    ("elasticsearch incidents", lambda: documents("incidents")),
    ("kibana", lambda: get("http://127.0.0.1:5601/api/status") and "answering"),
    ("local model", model),
]


if __name__ == "__main__":
    bad = 0
    for name, check in CHECKS:
        try:
            print(f"ok    {name}: {check()}")
        except Exception as e:
            bad += 1
            print(f"DOWN  {name}: {e}")
    sys.exit(1 if bad else 0)
