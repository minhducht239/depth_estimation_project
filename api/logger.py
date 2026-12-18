"""Thread-safe JSONL prediction logger for online serving observability."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PredictionLogger:
    """Appends structured JSONL inference records for downstream drift analysis."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.Lock()

    def log(self, record: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        payload = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **record,
        }
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
