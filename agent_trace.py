"""Trazabilidad de las decisiones del agente entrevistador (observabilidad).

Cada llamada al LLM se registra como una línea JSON en
logs/agent_trace/AAAA-MM-DD.jsonl con: momento, sesión, turno, endpoint,
campos recibidos del navegador, campos que entraron al prompt, huella SHA-256
del prompt, el prompt completo, el modelo usado, la respuesta, la latencia y
el error, si lo hubo. El registro no contiene imágenes ni video: el navegador
solo envía texto al backend.
"""
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone

TRACE_DIR = os.environ.get(
    "AGENT_TRACE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "agent_trace"),
)
_lock = threading.Lock()


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def record(**fields) -> dict:
    """Agrega un evento al archivo del día y lo devuelve."""
    now = datetime.now(timezone.utc)
    event = {"ts": now.isoformat(timespec="milliseconds"), **fields}
    if "prompt" in event:
        event["prompt_sha256"] = prompt_hash(event["prompt"])
    os.makedirs(TRACE_DIR, exist_ok=True)
    path = os.path.join(TRACE_DIR, now.strftime("%Y-%m-%d") + ".jsonl")
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = round((time.perf_counter() - self.t0) * 1000, 1)
        return False
