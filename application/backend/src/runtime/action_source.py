from __future__ import annotations

import csv
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING

import numpy as np
from loguru import logger
from physicalai.runtime import WorkerDiedError

from runtime.contract import (
    ErrorEvent,
    LoadModelCommand,
    SetFollowerSourceCommand,
    StartRecordingCommand,
    StartTaskCommand,
    StateData,
    StateEvent,
    StopTaskCommand,
)
from runtime.policy_loader import PolicyLoader, model_identity
from settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from physicalai.capture.frame import Frame
    from physicalai.robot.interface import Robot, RobotObservation
    from physicalai.runtime import PolicySource

    from runtime.callbacks.recording import RecordingState
    from runtime.contract import CommandMailbox, EventSink, FollowerSource
    from runtime.policy_loader import ModelIdentity, ObservationSnapshot

_REST_TICKS = 30
_DELTA_EMA_ALPHA = 0.05


class StudioActionSource:
    """Select the action sent by RobotRuntime from Studio's current mode."""

    def __init__(
        self,
        *,
        follower: Robot,
        leader: Robot | None,
        mailbox: CommandMailbox,
        event_sink: EventSink,
        fps: float,
        camera_keys: Sequence[str] = (),
        models_dir: Path | None = None,
    ) -> None:
        self._follower = follower
        self._leader = leader
        self._mailbox = mailbox
        self._event_sink = event_sink
        self._max_leader_failures = max(1, int(3 * fps))
        self._follower_source: FollowerSource = "hold"
        self._hold_target: np.ndarray | None = None
        self._last_leader_action: np.ndarray | None = None
        self._last_leader_timestamp: float | None = None
        self._leader_failures = 0
        self._leader_reads_enabled = leader is not None
        self._failure_logged = False
        self._bus: object | None = None
        self._session_id: str | None = None
        self._policy: PolicySource | None = None
        self._policy_lock = threading.Lock()
        self._attached_generation = 0
        self._arm_generation = 0
        self._arming = False
        self._model_loaded = False
        self._loaded_identity: ModelIdentity | None = None
        self._task: str | None = None
        self._policy_error_emitted = False
        self._last_robot_state: RobotObservation | None = None
        self._last_camera_frames: Mapping[str, Frame] = {}
        self._loader = PolicyLoader(
            event_sink=event_sink,
            on_ready=self._set_policy,
            camera_keys=camera_keys,
            models_dir=models_dir,
        )
        self._recording: RecordingState | None = None
        # Only run policy inference while the follower follows the policy; set
        # GATE_POLICY_ON_FOLLOWER_MODE=0 to restore the old always-infer behaviour.
        self._gate_policy_on_mode = os.getenv("GATE_POLICY_ON_FOLLOWER_MODE", "1") == "1"
        settings = get_settings()
        self._rest_fraction = settings.policy_adaptive_rest_threshold
        self._fast_fraction = settings.policy_request_threshold
        self._rest_delta = settings.policy_adaptive_rest_delta
        self._move_delta = settings.policy_adaptive_move_delta
        self._rest_ticks = 0
        self._delta_ema = 0.0
        self._at_rest = False
        self._diag_file: IO[str] | None = None
        self._diag_writer = None
        self._last_mode_logged: str | None = None

    @property
    def follower_source(self) -> FollowerSource:
        return self._follower_source

    def bind_recording(self, recording: RecordingState) -> None:
        """Attach session-owned recording flags so state events include them."""
        self._recording = recording

    def state_data(self) -> StateData:
        """Return the session state currently published to the browser."""
        recording = self._recording
        return StateData(
            connected=True,
            follower_source=self._follower_source,
            model_loaded=self._model_loaded,
            task=self._task,
            dataset_loaded=None if recording is None else recording.dataset_loaded,
            is_recording=None if recording is None else recording.is_recording,
            episodes_recorded=None if recording is None else recording.episodes_recorded,
        )

    def connect(self, *, bus: object, session_id: str) -> None:
        """Connect the leader once and remember runtime context for policy loads."""
        self._bus = bus
        self._session_id = session_id
        if self._leader is not None and not self._leader.is_connected():
            self._leader.connect()
        if self._leader is not None and self._leader.joint_names != self._follower.joint_names:
            raise ValueError("Leader and follower joint names must match for teleoperation")
        if os.getenv("DEBUG", "0") == "1" and self._diag_file is None:
            self._open_diag_csv()

    def _open_diag_csv(self) -> None:
        default_dir = Path.home() / ".local" / "share" / "physicalai" / "decision_loop_metrics"
        log_dir = Path(os.getenv("DECISION_LOOP_LOG_DIR", str(default_dir)))
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"action_delta_diag_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
        self._diag_file = path.open("w", newline="", encoding="utf-8")
        self._diag_writer = csv.writer(self._diag_file)
        joints = range(6)
        self._diag_writer.writerow(
            [
                "wall_time_s",
                "step",
                "follower_source",
                "model_loaded",
                "arming",
                "policy_action_valid",
                "max_abs_delta",
                "mean_abs_delta",
                "l2_delta",
                *(f"present_j{i}" for i in joints),
                *(f"target_j{i}" for i in joints),
                "cam_sig",
            ]
        )
        self._diag_file.flush()
        logger.info("Opened action delta diagnostic log at {}", path)

    def _close_diag_csv(self) -> None:
        if self._diag_file is not None:
            self._diag_file.close()
        self._diag_file = None
        self._diag_writer = None

    @staticmethod
    def _camera_signature(camera_frames: Mapping[str, Frame] | None) -> str:
        """Per-camera ``name:sequence:mean`` so frozen or stale feeds show up in the CSV."""
        if not camera_frames:
            return ""
        parts = []
        for name, frame in camera_frames.items():
            data = np.asarray(frame.data)
            parts.append(f"{name}:{frame.sequence}:{float(data[::16, ::16].mean()):.2f}")
        return "|".join(parts)

    def _log_diag(
        self,
        step: int,
        present: np.ndarray,
        policy_action: np.ndarray | None,
        camera_frames: Mapping[str, Frame] | None = None,
    ) -> None:
        if self._diag_writer is None or self._diag_file is None:
            return
        if policy_action is None and step % 30 != 0:
            return
        padded_present = (present.flatten().tolist() + [None] * 6)[:6]
        if policy_action is not None:
            target = np.asarray(policy_action, dtype=np.float32)
            delta = np.abs(target - present)
            stats = [float(delta.max()), float(delta.mean()), float(np.linalg.norm(target - present))]
            padded_target = (target.flatten().tolist() + [None] * 6)[:6]
        else:
            stats = [0.0, 0.0, 0.0]
            padded_target = [None] * 6
        self._diag_writer.writerow(
            [
                f"{time.time():.6f}",
                step,
                self._follower_source,
                self._model_loaded,
                self._arming,
                policy_action is not None,
                *(f"{s:.6f}" for s in stats),
                *padded_present,
                *padded_target,
                self._camera_signature(camera_frames),
            ]
        )
        if step % 30 == 0:
            self._diag_file.flush()

    def update(
        self,
        robot_state: RobotObservation,
        camera_frames: Mapping[str, Frame],
        step: int,
    ) -> np.ndarray:
        tick_timestamp = time.time()
        logger.debug("action_source tick step={} timestamp={}", step, tick_timestamp)
        self._last_robot_state = robot_state
        self._last_camera_frames = camera_frames
        self._drain_commands(robot_state)
        if self._hold_target is None:
            self._hold_target = np.array(robot_state.joint_positions, dtype=np.float32, copy=True)

        leader_action = self._read_leader(robot_state) if self._leader_reads_enabled else self._last_leader_action
        if self._follower_source != self._last_mode_logged:
            logger.info(
                "[StudioActionSource] step={} follower_source={} (model_loaded={}, arming={})",
                step,
                self._follower_source,
                self._model_loaded,
                self._arming,
            )
            self._last_mode_logged = self._follower_source

        if not self._gate_policy_on_mode or self._follower_source == "policy":
            policy_action = self._policy_action(robot_state, camera_frames, step)
            if self._policy is not None:
                self._adapt_request_threshold(
                    self._policy, np.asarray(robot_state.joint_positions, dtype=np.float32), policy_action
                )
        else:
            policy_action = None
        self._log_diag(
            step, np.asarray(robot_state.joint_positions, dtype=np.float32), policy_action, camera_frames
        )

        if self._follower_source == "teleop" and leader_action is not None:
            return leader_action
        if self._follower_source == "policy" and policy_action is not None:
            return policy_action
        return self._hold_target.copy()

    def disconnect(self) -> None:
        """Clear per-run state without stopping a loaded policy's execution worker."""
        self._close_diag_csv()
        self._last_mode_logged = None
        self._bus = None
        self._session_id = None
        self._hold_target = None
        self._last_leader_action = None
        self._last_leader_timestamp = None
        self._leader_failures = 0
        self._leader_reads_enabled = self._leader is not None
        self._failure_logged = False
        self._last_robot_state = None
        self._last_camera_frames = {}

    def shutdown_policy(self) -> None:
        """Stop in-flight loads and the policy execution worker. Session teardown only."""
        self._close_diag_csv()
        self._loader.shutdown()
        with self._policy_lock:
            self._cancel_arming_locked()
            policy = self._policy
            self._policy = None
            self._model_loaded = False
            self._loaded_identity = None
        if policy is not None:
            policy.disconnect()

    def _set_policy(self, source: PolicySource, generation: int, identity: ModelIdentity | None = None) -> None:
        with self._policy_lock:
            if generation < self._attached_generation:
                stale = True
                previous = None
            else:
                stale = False
                self._cancel_arming_locked()
                previous = self._policy
                self._policy = source
                self._attached_generation = generation
                self._model_loaded = True
                self._loaded_identity = identity
                self._policy_error_emitted = False
        if stale:
            source.disconnect()
            return
        self._emit_state()
        if previous is not None and previous is not source:
            previous.disconnect()

    def _latest_observation(self) -> ObservationSnapshot:
        if self._last_robot_state is None:
            return None
        return self._last_robot_state, self._last_camera_frames

    def _adapt_request_threshold(self, policy: PolicySource, present: np.ndarray, action: np.ndarray | None) -> None:
        """Commit to long chunks while at rest, re-plan fast while moving.

        ACT idles for ~50 steps from rest, so fast re-planning from a stationary arm never
        leaves rest. Rest needs ~1 s of a small smoothed delta; leaving rest needs a large delta, so
        wrist wobble at rest does not trigger fast re-planning.
        """
        if self._rest_fraction is None or action is None:
            return
        execution = getattr(policy, "_execution", None)
        chunk_size = getattr(execution, "chunk_size", 0)
        if not chunk_size:
            return
        delta = float(np.abs(np.asarray(action, dtype=np.float32) - present).max())
        self._delta_ema += _DELTA_EMA_ALPHA * (delta - self._delta_ema)
        if self._at_rest:
            at_rest = delta < self._move_delta
            self._rest_ticks = _REST_TICKS if at_rest else 0
        else:
            self._rest_ticks = self._rest_ticks + 1 if self._delta_ema < self._rest_delta else 0
            at_rest = self._rest_ticks >= _REST_TICKS
        if at_rest != self._at_rest:
            self._at_rest = at_rest
            logger.info("[StudioActionSource] adaptive threshold: {}", "rest (long commit)" if at_rest else "moving (fast)")
        fraction = self._rest_fraction if at_rest else self._fast_fraction
        execution._threshold_count = max(1, int(chunk_size * fraction))  # noqa: SLF001

    def _policy_action(
        self,
        robot_state: RobotObservation,
        camera_frames: Mapping[str, Frame],
        step: int,
    ) -> np.ndarray | None:
        with self._policy_lock:
            policy = self._policy
            if policy is None or self._arming:
                return None
            try:
                return policy.update(robot_state, camera_frames, step)
            except WorkerDiedError:
                raise
            except Exception as exc:
                self._drop_policy_to_hold(robot_state, exc)
                return None

    def _drop_policy_to_hold(self, robot_state: RobotObservation, exc: Exception) -> None:
        self._hold_target = np.array(robot_state.joint_positions, dtype=np.float32, copy=True)
        changed = self._follower_source != "hold"
        self._follower_source = "hold"
        # A policy that raised is not a policy worth reusing, so stop matching
        # it: re-entering inference should rebuild rather than skip back onto
        # the one that just failed.
        self._loaded_identity = None
        if not self._policy_error_emitted:
            logger.exception("Policy update failed; switching to hold")
            self._policy_error_emitted = True
            self._event_sink.emit(
                ErrorEvent(
                    message=str(exc) or "Policy inference failed.",
                    error_code="policy_inference_failed",
                )
            )
        if changed:
            self._emit_state()

    def _drain_commands(self, robot_state: RobotObservation) -> None:
        for command in self._mailbox.drain():
            if isinstance(command, LoadModelCommand):
                self._handle_load_model(command)
            elif isinstance(command, StartTaskCommand):
                self._handle_start_task(command)
            elif isinstance(command, StopTaskCommand):
                self._handle_stop_task(robot_state)
            elif isinstance(command, SetFollowerSourceCommand):
                self._handle_set_follower_source(command, robot_state)
            elif isinstance(command, StartRecordingCommand):
                self._handle_start_recording(command)

    def _handle_load_model(self, command: LoadModelCommand) -> None:
        if not command.force and self._loaded_identity == model_identity(command):
            # Rebuilding costs a compile, a warmup and a second copy of the
            # weights resident beside the running one, to arrive back where we
            # started. Return before touching anything: a policy already running
            # under this model must not be cancelled or dropped to hold, and the
            # client is past its readiness gate, so re-publishing model_loaded
            # False then True would only flash "Initializing" at someone already
            # watching a loaded model.
            logger.info("Model {} is already loaded; skipping the rebuild", command.model_id)
            return
        # Clear before the load, not after it fails: leaving the previous
        # identity in place would let a later request for that model match a
        # policy this load is about to replace.
        self._loaded_identity = None
        self._cancel_arming()
        self._model_loaded = False
        self._emit_state()
        if self._bus is None or self._session_id is None:
            self._event_sink.emit(
                ErrorEvent(
                    message="Cannot load a model before the runtime session is connected.",
                    error_code="model_load_failed",
                )
            )
            return
        self._loader.request(
            command,
            self._latest_observation,
            bus=self._bus,
            session_id=self._session_id,
        )

    def _handle_start_task(self, command: StartTaskCommand) -> None:
        if not self._arm_policy(task=command.task):
            return
        self._emit_state()

    def _handle_stop_task(self, robot_state: RobotObservation) -> None:
        self._cancel_arming()
        if self._follower_source == "hold":
            return
        self._follower_source = "hold"
        self._hold_target = np.array(robot_state.joint_positions, dtype=np.float32, copy=True)
        self._emit_state()

    def _handle_start_recording(self, command: StartRecordingCommand) -> None:
        if self._recording is None or not self._recording.start(command.task):
            self._event_sink.emit(
                ErrorEvent(
                    message="Load a dataset before starting a recording.",
                    error_code="dataset_not_loaded",
                )
            )
            return
        self._emit_state()

    def _handle_set_follower_source(self, command: SetFollowerSourceCommand, robot_state: RobotObservation) -> None:
        requested = command.follower_source
        if requested == "teleop" and self._leader is None:
            self._event_sink.emit(
                ErrorEvent(
                    message="Teleoperation requires a leader robot.",
                    error_code="leader_required",
                )
            )
            return
        if requested == "teleop" and not self._leader_reads_enabled:
            self._event_sink.emit(
                ErrorEvent(
                    message="The leader robot is not responding. Reconnect before resuming teleoperation.",
                    error_code="leader_connection_lost",
                )
            )
            return
        if requested == "policy":
            if not self._arm_policy(task=self._task):
                return
            self._emit_state()
            return
        self._cancel_arming()
        if requested == self._follower_source:
            return
        self._follower_source = requested
        if requested == "hold":
            self._hold_target = np.array(robot_state.joint_positions, dtype=np.float32, copy=True)
        self._emit_state()

    def _arm_policy(self, *, task: str | None) -> bool:
        """Reset the policy, then warm up off this thread. Return whether mode already switched."""
        with self._policy_lock:
            policy = self._policy
            if policy is None:
                self._event_sink.emit(
                    ErrorEvent(
                        message="No policy is loaded.",
                        error_code="policy_not_loaded",
                    )
                )
                return False
            try:
                if task is not None:
                    policy.set_task(task)
                policy.reset()
            except WorkerDiedError:
                raise
            except RuntimeError as exc:
                self._event_sink.emit(
                    ErrorEvent(
                        message=str(exc) or "Failed to arm the policy.",
                        error_code="policy_reset_failed",
                    )
                )
                return False
            self._task = task
            self._policy_error_emitted = False
            self._arm_generation += 1
            generation = self._arm_generation
            self._arming = True
        snapshot = self._latest_observation()
        if snapshot is None:
            with self._policy_lock:
                if generation != self._arm_generation or self._policy is not policy:
                    return False
                self._arming = False
                self._follower_source = "policy"
            return True
        thread = threading.Thread(
            target=self._finish_arm,
            name=f"policy-arm-{generation}",
            args=(policy, generation, snapshot),
            daemon=True,
        )
        thread.start()
        return False

    def _finish_arm(self, policy: PolicySource, generation: int, snapshot: ObservationSnapshot) -> None:
        """Warm the current observation, then switch into policy mode if still current."""
        if snapshot is None:
            return
        robot_state, camera_frames = snapshot
        try:
            policy.warmup(policy.to_model_input(robot_state, camera_frames))
        except Exception as exc:
            with self._policy_lock:
                if generation != self._arm_generation:
                    return
                self._arming = False
            logger.exception("Policy warmup failed; staying in hold")
            self._event_sink.emit(
                ErrorEvent(
                    message=str(exc) or "Failed to warm up the policy.",
                    error_code="policy_warmup_failed",
                )
            )
            return
        with self._policy_lock:
            if generation != self._arm_generation or self._policy is not policy:
                return
            self._arming = False
            self._follower_source = "policy"
        self._emit_state()

    def _cancel_arming(self) -> None:
        with self._policy_lock:
            self._cancel_arming_locked()

    def _cancel_arming_locked(self) -> None:
        self._arm_generation += 1
        self._arming = False

    def _read_leader(self, robot_state: RobotObservation) -> np.ndarray | None:
        if self._leader is None:
            return None
        try:
            observation = self._leader.get_observation()
            if self._last_leader_timestamp is not None and observation.timestamp <= self._last_leader_timestamp:
                raise ConnectionError("Leader observation did not advance")
            action = np.array(observation.joint_positions, dtype=np.float32, copy=True)
            if action.shape != robot_state.joint_positions.shape:
                raise ValueError(
                    f"Leader action shape {action.shape} does not match "
                    f"follower shape {robot_state.joint_positions.shape}"
                )
        except Exception as exc:
            self._leader_failures += 1
            if not self._failure_logged:
                logger.warning("Leader observation failed; using the last safe action: {}", exc)
                self._failure_logged = True
            if self._leader_failures >= self._max_leader_failures:
                self._disable_failed_leader(robot_state)
            return self._last_leader_action if self._last_leader_action is not None else self._hold_target

        self._leader_failures = 0
        self._failure_logged = False
        self._last_leader_timestamp = observation.timestamp
        self._last_leader_action = action
        return action

    def _disable_failed_leader(self, robot_state: RobotObservation) -> None:
        self._leader_reads_enabled = False
        self._hold_target = np.array(robot_state.joint_positions, dtype=np.float32, copy=True)
        changed = self._follower_source != "hold"
        self._follower_source = "hold"
        logger.error("Leader failed for {} consecutive ticks; switching to hold", self._leader_failures)
        if changed:
            self._emit_state()
        self._event_sink.emit(
            ErrorEvent(
                message="The leader robot stopped responding. The follower switched to hold.",
                error_code="leader_connection_lost",
            )
        )

    def _emit_state(self) -> None:
        self._event_sink.emit(StateEvent(data=self.state_data()))
