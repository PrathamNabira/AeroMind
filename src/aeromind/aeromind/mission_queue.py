#!/usr/bin/env python3
"""Sequential mission queue for ordered LLM flight steps.

Pure Python by design: this module must stay importable without ROS2, PX4,
Gazebo, or the LLM stack so it can be unit tested on any machine.
"""

import math
import time
from collections import deque


# Steps that finish when the vehicle reaches the translator target.
_ARRIVAL_ACTIONS = frozenset({
    'arm_offboard',
    'position_ned',
    'takeoff',  # legacy alias for arm_offboard
    'goto',     # legacy alias for position_ned
})

# Steps that finish when the translator's square pattern stops.
_SQUARE_ACTIONS = frozenset({'square_survey', 'square'})

# Orbit steps only auto-complete on elapsed time when no target is being
# searched for. A search orbit ends via target acquisition or a new command.
_ORBIT_ACTIONS = frozenset({'orbit'})


class MissionQueue:
    """Ordered queue of mission steps with translator-based completion checks."""

    def __init__(
        self,
        arrival_radius_m: float = 1.5,
        default_orbit_duration_sec: float = 60.0,
        clock=time.monotonic,
    ):
        """Configure completion thresholds.

        Args:
            arrival_radius_m: 3D distance at which arm_offboard/position_ned
                steps are considered complete.
            default_orbit_duration_sec: Timed-orbit duration used when an
                orbit step has no ``duration_sec`` field.
            clock: Injectable monotonic clock for tests.
        """
        self.arrival_radius_m = float(arrival_radius_m)
        self.default_orbit_duration_sec = float(default_orbit_duration_sec)
        self._clock = clock

        self._pending: deque = deque()
        self._active: dict | None = None
        self._active_started = None
        self.total_steps = 0
        self.completed_steps = 0

    # ─── Queue management ──────────────────────────────────────────────

    def load(self, steps) -> int:
        """Replace the queue with ``steps`` and return the number loaded.

        Each step must be a non-empty dict with an ``action`` string. The
        first step is not started automatically; call :meth:`advance`.
        """
        if isinstance(steps, (str, bytes)) or not isinstance(
            steps, (list, tuple)
        ):
            raise ValueError('steps must be a list or tuple of dicts')

        prepared = []
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                raise ValueError(f'step {index} must be a dict')
            action = step.get('action')
            if not action or not isinstance(action, str):
                raise ValueError(f"step {index} is missing a string 'action'")
            prepared.append(dict(step))

        self.clear()
        self._pending.extend(prepared)
        self.total_steps = len(self._pending)
        return self.total_steps

    def clear(self) -> int:
        """Drop the active and pending steps; return how many were discarded."""
        discarded = len(self._pending) + (1 if self._active is not None else 0)
        self._pending.clear()
        self._active = None
        self._active_started = None
        self.total_steps = 0
        self.completed_steps = 0
        return discarded

    def advance(self) -> dict | None:
        """Make the next pending step active and return a copy of it."""
        if self._active is not None:
            return dict(self._active)
        if not self._pending:
            return None
        self._active = self._pending.popleft()
        self._active_started = self._clock()
        return dict(self._active)

    # ─── Completion ────────────────────────────────────────────────────

    def check_completion(
        self,
        pos_ned,
        translator,
        elapsed_sec: float,
    ) -> bool:
        """Return True if the active step is complete and advance the queue.

        Args:
            pos_ned: Current ``(x, y, z)`` position in metres, or ``None`` when
                odometry is unavailable.
            translator: Object exposing ``target_x``, ``target_y``, ``target_z``
                and ``square_active`` (normally ``CommandTranslator``).
            elapsed_sec: Seconds spent on the active step.

        When this returns True, ``active_step`` already points at the next
        pending step, or is ``None`` when the mission is finished.
        """
        if self._active is None:
            return False
        if not self._step_complete(pos_ned, translator, float(elapsed_sec)):
            return False

        self.completed_steps += 1
        self._active = self._pending.popleft() if self._pending else None
        self._active_started = self._clock() if self._active is not None else None
        return True

    def _step_complete(self, pos_ned, translator, elapsed_sec: float) -> bool:
        action = self._active.get('action')

        if action in _ARRIVAL_ACTIONS:
            if pos_ned is None:
                return False
            target = (
                float(translator.target_x),
                float(translator.target_y),
                float(translator.target_z),
            )
            current = (float(pos_ned[0]), float(pos_ned[1]), float(pos_ned[2]))
            return math.dist(current, target) < self.arrival_radius_m

        if action in _SQUARE_ACTIONS:
            return not bool(translator.square_active)

        if action in _ORBIT_ACTIONS:
            if self._active.get('target_class'):
                return False
            duration = self._orbit_duration(self._active)
            return elapsed_sec >= duration

        # set_heading, set_speed, look_at_gps and any other one-shot command
        # has no measurable completion condition.
        return True

    def _orbit_duration(self, step: dict) -> float:
        try:
            duration = float(
                step.get('duration_sec', self.default_orbit_duration_sec)
            )
        except (TypeError, ValueError):
            duration = self.default_orbit_duration_sec
        return max(0.0, duration)

    # ─── State ─────────────────────────────────────────────────────────

    @property
    def active_step(self) -> dict | None:
        """Copy of the active step, or None."""
        return dict(self._active) if self._active is not None else None

    @property
    def pending_steps(self) -> tuple:
        """Copies of the steps still waiting behind the active one."""
        return tuple(dict(step) for step in self._pending)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def active_elapsed_sec(self) -> float:
        """Seconds since the active step started (0 when idle)."""
        if self._active_started is None:
            return 0.0
        return self._clock() - self._active_started

    def is_empty(self) -> bool:
        return self._active is None and not self._pending

    def __len__(self) -> int:
        """Number of steps still waiting behind the active step."""
        return len(self._pending)
