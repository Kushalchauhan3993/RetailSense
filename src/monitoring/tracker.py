"""
RetailSense - Model Monitor
Tracks prediction logs, detects drift, computes live metrics.
"""

import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelMonitor:
    def __init__(self, log_path="data/processed/prediction_log.json"):
        self.log_path = Path(log_path)
        self.log      = self._load_log()

    def _load_log(self):
        if self.log_path.exists():
            with open(self.log_path) as f:
                return json.load(f)
        return {"predictions": [], "requests": 0, "errors": 0}

    def _save_log(self):
        with open(self.log_path, "w") as f:
            json.dump(self.log, f, indent=2)

    def log_prediction(self, model, steps, avg_pred, latency_ms):
        entry = {
            "timestamp":  datetime.now().isoformat(),
            "model":      model,
            "steps":      steps,
            "avg_pred":   round(avg_pred, 2),
            "latency_ms": round(latency_ms, 1),
        }
        self.log["predictions"].append(entry)
        self.log["requests"] += 1
        self._save_log()

    def log_error(self):
        self.log["errors"] += 1
        self._save_log()

    def get_stats(self):
        preds = self.log["predictions"]
        if not preds:
            return {"requests": 0, "errors": 0, "avg_latency_ms": 0, "error_rate": 0}
        avg_lat = sum(p["latency_ms"] for p in preds) / len(preds)
        return {
            "total_requests":  self.log["requests"],
            "total_errors":    self.log["errors"],
            "avg_latency_ms":  round(avg_lat, 1),
            "error_rate_pct":  round(self.log["errors"] / max(self.log["requests"], 1) * 100, 2),
            "last_prediction": preds[-1]["timestamp"] if preds else "N/A",
        }
