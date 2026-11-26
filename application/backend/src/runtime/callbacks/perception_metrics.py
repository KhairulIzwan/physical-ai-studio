"""Perception/control-tick telemetry: cadence, staleness and camera frame age.

Counterpart of :class:`InferenceMetricsCallback` (decision loop) and
``ActuatorLoop100Hz`` (actuator loop) for the camera-gated perception tick.
One CSV row per tick is written on close() for offline analysis.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from physicalai.runtime import TickEvent

_RAW_METRICS_DIR = Path.home() / ".local" / "share" / "physicalai" / "perception_loop_metrics"


class PerceptionMetricsCallback:
    """Record per-tick period, loop duration, stale-observation flag and camera frame age/sequence."""

    def __init__(self) -> None:
        self._rows: list[dict[str, float | int | bool]] = []
        self._camera_keys: list[str] = []

    def on_tick(self, event: TickEvent) -> None:
        now_wall = time.time()
        now_mono = time.monotonic()
        row: dict[str, float | int | bool] = {
            "step": event.step,
            "timestamp": event.timestamp,
            "loop_duration_ms": event.loop_duration_s * 1000.0,
            "sleep_ms": event.sleep_time_s * 1000.0,
            "stale_obs": event.stale_obs,
            "emit_lag_ms": (now_wall - event.timestamp) * 1000.0,
        }
        for key, frame in event.camera_frames.items():
            if key not in self._camera_keys:
                self._camera_keys.append(key)
            row[f"{key}_seq"] = frame.sequence
            row[f"{key}_age_ms"] = (now_mono - frame.timestamp) * 1000.0
        self._rows.append(row)

    def get_metrics_summary(self) -> dict[str, float]:
        if len(self._rows) < 2:
            return {}
        ts = np.array([r["timestamp"] for r in self._rows])
        periods_ms = np.diff(ts) * 1000.0
        summary = {
            "ticks": float(len(self._rows)),
            "mean_hz": float(1000.0 / np.mean(periods_ms)),
            "std_period_ms": float(np.std(periods_ms)),
            "max_period_ms": float(np.max(periods_ms)),
            "stale_obs_ticks": float(sum(bool(r["stale_obs"]) for r in self._rows)),
        }
        for key in self._camera_keys:
            seqs = np.array([r[f"{key}_seq"] for r in self._rows if f"{key}_seq" in r])
            ages = np.array([r[f"{key}_age_ms"] for r in self._rows if f"{key}_age_ms" in r])
            if len(seqs) > 1:
                summary[f"{key}_dropped_or_repeated"] = float(np.sum(np.diff(seqs) != 1))
                summary[f"{key}_p95_age_ms"] = float(np.percentile(ages, 95))
        return summary

    def close(self) -> None:
        summary = self.get_metrics_summary()
        if not summary:
            return
        logger.info("Perception loop metrics: {}", summary)
        cam_cols = [c for k in self._camera_keys for c in (f"{k}_seq", f"{k}_age_ms")]
        cols = ["step", "timestamp", "loop_duration_ms", "sleep_ms", "stale_obs", "emit_lag_ms", *cam_cols]
        try:
            _RAW_METRICS_DIR.mkdir(parents=True, exist_ok=True)
            path = _RAW_METRICS_DIR / f"perception_loop_{time.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=cols, restval="")
                writer.writeheader()
                writer.writerows(self._rows)
            logger.info("Perception loop: raw per-tick metrics written to {}", path)
        except OSError:
            logger.exception("Perception loop: failed to write raw metrics CSV")
