"""Stage B2: CPU placement and real-time priority for the perception/decision path.

Layout on the 368H (CPU 0-3 = P-cores, 4-11 = 4.0 GHz E-cores):
  * CPU 2           -- actuator thread (see ActuatorLoop100Hz)
  * CPUs 0, 1, 3    -- control/perception tick and policy inference threads
  * CPUs 4-7        -- camera publisher worker processes

Enabled with ``RUNTIME_TUNED=1`` (off by default until validated). Every step
logs a warning on failure instead of raising.
"""

from __future__ import annotations

import os

import psutil
from loguru import logger

_CONTROL_CPUS = {int(c) for c in os.environ.get("RUNTIME_CONTROL_CPUS", "0,1,3").split(",")}
_CAMERA_CPUS = {int(c) for c in os.environ.get("RUNTIME_CAMERA_CPUS", "4,5,6,7").split(",")}
_CONTROL_PRIO = 50
_CAMERA_PRIO = 40


def runtime_tuning_enabled() -> bool:
    """Return True when ``RUNTIME_TUNED=1`` is set."""
    return os.environ.get("RUNTIME_TUNED", "0") == "1"


def apply_control_thread_tuning() -> None:
    """Tune the calling thread; threads it spawns later (e.g. inference) inherit placement and priority."""
    try:
        os.sched_setaffinity(0, _CONTROL_CPUS)
    except OSError as e:
        logger.warning("RuntimeTuning: control affinity {} failed: {}", sorted(_CONTROL_CPUS), e)
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(_CONTROL_PRIO))
    except OSError as e:
        logger.warning("RuntimeTuning: SCHED_FIFO {} failed: {}", _CONTROL_PRIO, e)
    logger.info(
        "RuntimeTuning control thread: policy={} prio={} cpus={}",
        os.sched_getscheduler(0),
        os.sched_getparam(0).sched_priority,
        sorted(os.sched_getaffinity(0)),
    )


def apply_camera_worker_tuning() -> None:
    """Pin camera publisher worker processes (spawned by the backend, not this session) to the camera CPUs."""
    tuned = []
    for child in psutil.process_iter(["cmdline"]):
        try:
            if "_publisher_worker" not in " ".join(child.info["cmdline"] or []):
                continue
            os.sched_setaffinity(child.pid, _CAMERA_CPUS)
            os.sched_setscheduler(child.pid, os.SCHED_FIFO, os.sched_param(_CAMERA_PRIO))
            tuned.append(child.pid)
        except (OSError, psutil.Error) as e:
            logger.warning("RuntimeTuning: camera worker {} tuning failed: {}", child.pid, e)
    logger.info("RuntimeTuning camera workers tuned: {} -> cpus={}", tuned, sorted(_CAMERA_CPUS))
