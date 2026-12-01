"""
MetricsStore: thread-safe per-optimizer / per-ablation-cell metrics history.
Extended with ablation metadata support for the Goyal et al. study.
"""

import copy
import threading
from typing import Any, Dict, Optional


class MetricsStore:
    """Thread-safe per-optimizer / per-ablation-cell metrics history."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data: Dict[str, dict] = {}

    def ensure_optimizer(self, opt_name: str) -> None:
        with self._lock:
            if opt_name not in self._data:
                self._data[opt_name] = {
                    "train": [],
                    "val": [],
                    "status": "pending",
                    "metadata": {},
                }

    def update(self, opt_name: str, **metrics) -> None:
        with self._lock:
            if opt_name not in self._data:
                self._data[opt_name] = {"train": [], "val": [], "status": "pending", "metadata": {}}
            row = metrics
            if metrics.get("phase") == "val":
                self._data[opt_name]["val"].append({k: v for k, v in row.items() if k != "phase"})
            else:
                self._data[opt_name]["train"].append({k: v for k, v in row.items() if k != "phase"})

    def set_metadata(self, opt_name: str, metadata: Dict[str, Any]) -> None:
        """Set ablation metadata (batch_size, scaling, warmup, etc.)"""
        with self._lock:
            if opt_name not in self._data:
                self._data[opt_name] = {"train": [], "val": [], "status": "pending", "metadata": {}}
            if "metadata" not in self._data[opt_name]:
                self._data[opt_name]["metadata"] = {}
            self._data[opt_name]["metadata"].update(metadata)

    def get_metadata(self, opt_name: str) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data.get(opt_name, {}).get("metadata", {}))

    def get(self, opt_name: str) -> dict:
        with self._lock:
            return copy.deepcopy(self._data.get(opt_name, {"train": [], "val": [], "status": "unknown", "metadata": {}}))

    def get_all(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def set_status(self, opt_name: str, status: str) -> None:
        with self._lock:
            if opt_name in self._data:
                self._data[opt_name]["status"] = status

    def snapshot(self) -> dict:
        return self.get_all()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def remove(self, opt_name: str) -> None:
        with self._lock:
            self._data.pop(opt_name, None)
