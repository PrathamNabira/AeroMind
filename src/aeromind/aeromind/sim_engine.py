#!/usr/bin/env python3
"""Lightweight 10 Hz 3D kinematics simulator without ROS2 or Gazebo.

Reuses the real pure-Python core modules (:class:`LLMClient`,
:class:`SafetyGuard`, and :class:`MissionQueue`) alongside a pure-Python
kinematics/world model matching ``worlds/aeromind_demo.sdf`` so the full
autonomous pipeline can be tested and demoed on any machine.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aeromind.llm_client import LLMClient
from aeromind.mission_queue import MissionQueue
from aeromind.safety_guard import SafetyGuard

logger = logging.getLogger(__name__)

# Valid active flight modes tracked by SimEngine.
FLIGHT_MODES = frozenset({
    'IDLE',
    'OFFBOARD',
    'ORBIT',
    'SQUARE',
    'LANDING',
    'RTL',
})

# Default spherical origin matching worlds/aeromind_demo.sdf.
DEFAULT_HOME_LAT = 47.397971057728974
DEFAULT_HOME_LON = 8.546163739800146
DEFAULT_HOME_ALT_MSL = 488.0

# Simulated YOLO sensor envelope.
YOLO_MAX_RANGE_M = 25.0
YOLO_HALF_FOV_RAD = math.radians(45.0)
YOLO_NADIR_RADIUS_M = 5.0

# Common COCO class names the mock planner/detector recognize.
_KNOWN_TARGET_CLASSES = (
    'person',
    'car',
    'truck',
    'motorcycle',
    'bicycle',
    'bus',
    'dog',
    'cat',
    'boat',
    'airplane',
)

_RESET_COMMANDS = frozenset({
    'reset',
    'reset memory',
    'clear memory',
    'new mission',
})


def _wrap_angle(angle_rad: float) -> float:
    """Wrap an angle in radians to ``[-pi, pi]``."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class _SimTranslatorState:
    """Pure-Python setpoint/pattern state compatible with MissionQueue."""

    home_lat: float = DEFAULT_HOME_LAT
    home_lon: float = DEFAULT_HOME_LON
    home_alt: float = DEFAULT_HOME_ALT_MSL
    home_set: bool = True

    target_x: float = 0.0
    target_y: float = 0.0
    target_z: float = -10.0
    target_yaw: float = float('nan')
    target_speed: float = 5.0

    orbiting: bool = False
    orbit_center_x: float = 0.0
    orbit_center_y: float = 0.0
    orbit_radius: float = 20.0
    orbit_speed: float = 5.0
    orbit_alt_z: float = -20.0
    orbit_angle: float = 0.0

    square_active: bool = False
    square_waypoints: list[tuple[float, float]] = field(default_factory=list)
    square_wp_index: int = 0
    square_alt_z: float = -20.0
    square_speed: float = 2.0
    square_threshold: float = 1.0
    square_loops: int = 1
    square_loops_done: int = 0

    def gps_to_local(self, lat: float, lon: float, alt: float) -> tuple[float, float, float]:
        """Convert GPS coordinates to local NED frame relative to home."""
        if not self.home_set:
            return 0.0, 0.0, -(alt - self.home_alt)
        dlat = lat - self.home_lat
        dlon = lon - self.home_lon
        north_m = dlat * 111_139.0
        east_m = dlon * 111_139.0 * math.cos(math.radians(self.home_lat))
        down_m = -(alt - self.home_alt)
        return north_m, east_m, down_m

    def update_position(self, x: float, y: float, z: float) -> None:
        """Advance square survey waypoints when within threshold."""
        if self.square_active and self.square_waypoints:
            wp = self.square_waypoints[self.square_wp_index]
            dist = math.hypot(x - wp[0], y - wp[1])
            if dist < self.square_threshold:
                next_index = self.square_wp_index + 1
                if next_index >= len(self.square_waypoints):
                    self.square_loops_done += 1
                    if self.square_loops_done >= self.square_loops:
                        self.square_active = False
                        self.square_wp_index = 0
                        return
                    next_index = 0

                self.square_wp_index = next_index
                wp = self.square_waypoints[self.square_wp_index]
                self.target_x = wp[0]
                self.target_y = wp[1]


class _MockRulePlanner:
    """Rule-based fallback planner used when LLM mode is ``'mock'``."""

    def __init__(self, geofence_radius_m: float = 250.0):
        self.geofence_radius_m = float(geofence_radius_m)

    def plan(self, messages: list[dict[str, Any]]) -> str:
        """Parse the latest user prompt message and return a JSON command string."""
        user_msg = ''
        for msg in reversed(messages):
            if msg.get('role') == 'user':
                user_msg = str(msg.get('content', ''))
                break

        mission_text = self._extract_section(user_msg, 'USER MISSION:', 'CURRENT DRONE STATE:')
        state_text = self._extract_section(user_msg, 'CURRENT DRONE STATE:', 'YOLO DETECTIONS:')

        armed = 'Armed: True' in state_text
        cur_x, cur_y, cur_z = self._parse_ned_position(state_text)
        cur_alt = abs(cur_z) if abs(cur_z) >= 1.0 else 20.0

        plan = self._build_plan(mission_text.strip(), armed, cur_x, cur_y, cur_alt)
        return json.dumps(plan)

    @staticmethod
    def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
        start = text.find(start_marker)
        if start == -1:
            return text
        start += len(start_marker)
        end = text.find(end_marker, start)
        if end == -1:
            return text[start:].strip()
        return text[start:end].strip()

    @staticmethod
    def _parse_ned_position(state_text: str) -> tuple[float, float, float]:
        match = re.search(
            r'Local position \(NED\):\s*x=([-+]?\d*\.?\d+)m,\s*y=([-+]?\d*\.?\d+)m,\s*z=([-+]?\d*\.?\d+)m',
            state_text,
        )
        if not match:
            return 0.0, 0.0, 0.0
        return float(match.group(1)), float(match.group(2)), float(match.group(3))

    def _build_plan(
        self,
        command: str,
        armed: bool,
        cur_x: float,
        cur_y: float,
        cur_alt: float,
    ) -> dict[str, Any]:
        low = command.lower()

        # 1. Explicit geofence test preset or geofence probe.
        if 'geofence' in low or 'out of bounds' in low or 'outside fence' in low:
            probe = max(350.0, self.geofence_radius_m + 100.0)
            return {
                'thought': (
                    f'Testing SafetyGuard geofence enforcement by requesting '
                    f'NED ({probe:.0f}, 0, -25) beyond {self.geofence_radius_m:.0f} m.'
                ),
                'action': 'position_ned',
                'x': probe,
                'y': 0.0,
                'z': -25.0,
            }

        # 2. Immediate emergency / termination commands.
        if re.search(r'\b(rtl|return to launch|return home|go home|come back)\b', low):
            return {
                'thought': 'Commanding Return-To-Launch to home (0, 0) and landing.',
                'action': 'rtl',
            }

        if re.search(r'\b(hold|stop|freeze|abort|hover|wait)\b', low):
            return {
                'thought': 'Stopping active movement/patterns and holding current position.',
                'action': 'hold',
            }

        if re.search(r'\b(land|touch down)\b', low) and 'take' not in low and 'square' not in low:
            return {
                'thought': 'Landing vertically at the current NED position.',
                'action': 'land',
            }

        # 3. Multi-clause chains ("takeoff to 20m, fly 30m north, then rtl").
        clauses = [c.strip() for c in re.split(r'\bthen\b|->|;', low) if c.strip()]
        if len(clauses) > 1:
            steps = []
            plan_armed = armed
            px, py, palt = cur_x, cur_y, cur_alt
            for clause in clauses:
                sub = self._build_plan(clause, plan_armed, px, py, palt)
                sub_steps = sub.get('steps') or [
                    {k: v for k, v in sub.items() if k != 'thought'}
                ]
                for step in sub_steps:
                    steps.append(step)
                    act = step.get('action')
                    if act in ('arm_offboard', 'takeoff'):
                        plan_armed = True
                        if 'alt_z' in step:
                            palt = abs(float(step['alt_z']))
                        elif 'alt' in step:
                            palt = abs(float(step['alt']))
                    elif act == 'position_ned':
                        px = float(step.get('x', px))
                        py = float(step.get('y', py))
                        palt = abs(float(step.get('z', -palt)))
            if steps:
                return {
                    'thought': f'Executing {len(steps)}-step mission sequence for "{command}".',
                    'steps': steps,
                }

        # 4. Search / detect object -> orbit with target_class.
        target_class = self._extract_target_class(low)
        if target_class or re.search(r'\b(search|find|scan|locate|orbit|circle|loiter)\b', low):
            alt = self._extract_altitude(low, default=cur_alt if armed else 20.0)
            radius = self._extract_number_after(low, r'(?:radius|r)\s*(?:=|of)?\s*([-+]?\d*\.?\d+)', 20.0)
            speed = self._extract_number_after(low, r'(?:speed|at)\s*([-+]?\d*\.?\d+)\s*m/?s', 5.0)
            duration = self._extract_number_after(low, r'(?:for)\s*([-+]?\d*\.?\d+)\s*(?:s|sec|seconds)', None)

            orbit_step: dict[str, Any] = {
                'action': 'orbit',
                'cx': 0.0,
                'cy': 0.0,
                'alt_z': -abs(alt),
                'radius': radius,
                'speed': speed,
            }
            if target_class:
                orbit_step['target_class'] = target_class
                thought = (
                    f'Orbiting origin (0, 0) at {abs(alt):.0f} m AGL '
                    f'with {radius:.0f} m radius to search for "{target_class}".'
                )
            else:
                if duration is not None:
                    orbit_step['duration_sec'] = duration
                thought = (
                    f'Loitering in a {radius:.0f} m circular orbit around origin '
                    f'at {abs(alt):.0f} m AGL.'
                )

            if not armed:
                return {
                    'thought': f'Vehicle is disarmed. Arming to {abs(alt):.0f} m AGL first. {thought}',
                    'steps': [
                        {'action': 'arm_offboard', 'alt_z': -abs(alt)},
                        orbit_step,
                    ],
                }
            return {'thought': thought, **orbit_step}

        # 5. Square survey (handles "Take off 20m & 30m square", etc.).
        if 'square' in low or 'survey' in low:
            alt = self._extract_altitude(low, default=cur_alt if armed else 20.0)
            side = self._extract_square_side(low, default=30.0)
            loops = int(self._extract_number_after(low, r'(\d+)\s*(?:loops?|laps?)', 1))
            speed = self._extract_number_after(low, r'([-+]?\d*\.?\d+)\s*m/?s', 4.0)
            survey_step = {
                'action': 'square_survey',
                'side': side,
                'alt_z': -abs(alt),
                'speed': speed,
                'loops': max(1, loops),
            }
            if not armed:
                return {
                    'thought': (
                        f'Arming in OFFBOARD mode, climbing to {abs(alt):.0f} m AGL, '
                        f'then executing a {side:.0f} m square survey.'
                    ),
                    'steps': [
                        {'action': 'arm_offboard', 'alt_z': -abs(alt)},
                        survey_step,
                    ],
                }
            steps: list[dict[str, Any]] = []
            if abs(cur_alt - abs(alt)) > 1.5:
                steps.append({
                    'action': 'position_ned',
                    'x': round(cur_x, 2),
                    'y': round(cur_y, 2),
                    'z': -abs(alt),
                })
            steps.append(survey_step)
            if len(steps) == 1:
                return {
                    'thought': f'Executing a {side:.0f} m square survey at {abs(alt):.0f} m AGL.',
                    **survey_step,
                }
            return {
                'thought': f'Adjusting to {abs(alt):.0f} m AGL and executing a {side:.0f} m square survey.',
                'steps': steps,
            }

        # 6. Speed / Heading adjustments.
        if 'speed' in low:
            spd = self._extract_number_after(low, r'speed\s*(?:to|=)?\s*([-+]?\d*\.?\d+)', 5.0)
            return {
                'thought': f'Updating target speed to {spd:.1f} m/s.',
                'action': 'set_speed',
                'speed': spd,
            }

        if 'heading' in low or re.search(r'\bface\s+(north|east|south|west)\b', low):
            deg = self._extract_heading(low)
            return {
                'thought': f'Rotating heading to {deg:.0f} degrees.',
                'action': 'set_heading',
                'heading_deg': deg,
            }

        # 7. Explicit NED coordinates or directional flight.
        coords = self._extract_coordinates(low, cur_x, cur_y, cur_alt if armed else 20.0)
        if coords is not None:
            tx, ty, talt = coords
            pos_step = {
                'action': 'position_ned',
                'x': round(tx, 2),
                'y': round(ty, 2),
                'z': round(-abs(talt), 2),
            }
            dist = math.hypot(tx, ty)
            if dist > self.geofence_radius_m:
                # Let SafetyGuard intercept out-of-fence targets directly.
                return {
                    'thought': (
                        f'Flying to NED ({tx:.1f}, {ty:.1f}, {-abs(talt):.1f}) '
                        f'as requested.'
                    ),
                    **pos_step,
                }
            if not armed:
                return {
                    'thought': (
                        f'Arming to {abs(talt):.0f} m AGL, then flying to '
                        f'NED ({tx:.1f}, {ty:.1f}, {-abs(talt):.1f}).'
                    ),
                    'steps': [
                        {'action': 'arm_offboard', 'alt_z': -abs(talt)},
                        pos_step,
                    ],
                }
            return {
                'thought': f'Flying to NED ({tx:.1f}, {ty:.1f}, {-abs(talt):.1f}).',
                **pos_step,
            }

        # 8. Simple takeoff / climb.
        if re.search(r'\b(take\s*off|takeoff|arm|climb|ascend)\b', low):
            alt = self._extract_altitude(low, default=20.0)
            if not armed:
                return {
                    'thought': f'Arming in OFFBOARD mode and climbing to {abs(alt):.0f} m AGL.',
                    'action': 'arm_offboard',
                    'alt_z': -abs(alt),
                }
            return {
                'thought': f'Climbing/adjusting altitude to {abs(alt):.0f} m AGL.',
                'action': 'position_ned',
                'x': round(cur_x, 2),
                'y': round(cur_y, 2),
                'z': -abs(alt),
            }

        return {
            'thought': f'Could not map "{command}" to a specific maneuver; holding safely.',
            'action': 'hold',
        }

    @staticmethod
    def _extract_target_class(low: str) -> str | None:
        for cls in _KNOWN_TARGET_CLASSES:
            if re.search(rf'\b{cls}\b', low):
                return cls
        return None

    @staticmethod
    def _extract_number_after(text: str, pattern: str, default: float | None) -> float | None:
        match = re.search(pattern, text)
        if not match:
            return default
        return float(match.group(1))

    @staticmethod
    def _extract_altitude(low: str, default: float = 20.0) -> float:
        patterns = (
            r'(?:take\s*off|takeoff|climb|ascend|alt(?:itude)?|at|to)\s*(?:to\s*)?([-+]?\d*\.?\d+)\s*m\b',
            r'\bz\s*=\s*([-+]?\d*\.?\d+)',
            r'([-+]?\d*\.?\d+)\s*m\s*(?:agl|alt|altitude|high|up)',
        )
        for pat in patterns:
            match = re.search(pat, low)
            if match:
                return abs(float(match.group(1)))
        return abs(default)

    @staticmethod
    def _extract_square_side(low: str, default: float = 30.0) -> float:
        match = re.search(r'([-+]?\d*\.?\d+)\s*m?\s*(?:square|box|survey)', low)
        if match:
            return max(5.0, float(match.group(1)))
        match = re.search(r'square\s*(?:of\s*)?([-+]?\d*\.?\d+)\s*m', low)
        if match:
            return max(5.0, float(match.group(1)))
        return default

    @staticmethod
    def _extract_heading(low: str) -> float:
        cardinals = {'north': 0.0, 'east': 90.0, 'south': 180.0, 'west': 270.0}
        for name, deg in cardinals.items():
            if re.search(rf'\b{name}\b', low):
                return deg
        match = re.search(r'([-+]?\d*\.?\d+)', low)
        return float(match.group(1)) % 360.0 if match else 0.0

    def _extract_coordinates(
        self,
        low: str,
        cur_x: float,
        cur_y: float,
        default_alt: float,
    ) -> tuple[float, float, float] | None:
        x_match = re.search(r'\bx\s*=?\s*([-+]?\d*\.?\d+)', low)
        y_match = re.search(r'\by\s*=?\s*([-+]?\d*\.?\d+)', low)
        z_match = re.search(r'\bz\s*=?\s*([-+]?\d*\.?\d+)', low)
        if x_match or y_match:
            tx = float(x_match.group(1)) if x_match else cur_x
            ty = float(y_match.group(1)) if y_match else cur_y
            talt = abs(float(z_match.group(1))) if z_match else self._extract_altitude(low, default_alt)
            return tx, ty, talt

        dx = 0.0
        dy = 0.0
        moved = False
        for match in re.finditer(r'([-+]?\d*\.?\d+)\s*m?\s*(north|south|east|west)\b', low):
            dist = float(match.group(1))
            direction = match.group(2)
            moved = True
            if direction == 'north':
                dx += dist
            elif direction == 'south':
                dx -= dist
            elif direction == 'east':
                dy += dist
            elif direction == 'west':
                dy -= dist

        if moved:
            talt = self._extract_altitude(low, default_alt)
            return cur_x + dx, cur_y + dy, talt

        return None


def resolve_llm_config(
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
) -> dict[str, Any]:
    """Resolve LLM provider settings from explicit args and environment variables."""
    api_key_env = (
        api_key_env
        or os.environ.get('LLM_API_KEY_ENV', '').strip()
        or 'OPENAI_API_KEY'
    )
    raw_provider = (
        provider
        or os.environ.get('LLM_PROVIDER', '').strip()
        or os.environ.get('DRONE_LLM_PROVIDER', '').strip()
        or 'auto'
    ).lower()

    env_base_url = (
        base_url
        or os.environ.get('LLM_BASE_URL', '').strip()
        or os.environ.get('OPENAI_BASE_URL', '').strip()
        or os.environ.get('OLLAMA_URL', '').strip()
        or None
    )
    env_model = (
        model
        or os.environ.get('LLM_MODEL', '').strip()
        or os.environ.get('OPENAI_MODEL', '').strip()
        or os.environ.get('OLLAMA_MODEL', '').strip()
        or None
    )

    if raw_provider == 'auto':
        if os.environ.get(api_key_env, '').strip():
            resolved_provider = 'openai_compatible'
        elif os.environ.get('OLLAMA_URL', '').strip() or os.environ.get('OLLAMA_HOST', '').strip():
            resolved_provider = 'ollama'
        else:
            resolved_provider = 'mock'
    elif raw_provider in ('mock', 'ollama', 'openai_compatible'):
        resolved_provider = raw_provider
    else:
        raise ValueError(
            f'Unsupported LLM provider {raw_provider!r}; '
            "expected 'mock', 'ollama', 'openai_compatible', or 'auto'"
        )

    if resolved_provider == 'openai_compatible' and not env_model:
        env_model = 'gpt-4o-mini'
    elif resolved_provider == 'ollama' and not env_model:
        env_model = 'qwen2.5:7b'
    elif resolved_provider == 'mock' and not env_model:
        env_model = 'mock-rule-planner'

    return {
        'provider': resolved_provider,
        'base_url': env_base_url,
        'model': env_model,
        'api_key_env': api_key_env,
    }


class SimEngine:
    """Pure-Python 10 Hz 3D drone simulator and autonomous mission pipeline."""

    def __init__(
        self,
        llm_provider: str | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        llm_api_key_env: str | None = None,
        llm_timeout_sec: float = 30.0,
        rate_hz: float = 10.0,
        min_alt_m: float = 5.0,
        max_alt_m: float = 120.0,
        max_speed_mps: float = 10.0,
        max_geofence_radius_m: float = 250.0,
        arrival_radius_m: float = 1.5,
        default_orbit_duration_sec: float = 60.0,
        detection_confirm_frames: int = 3,
        low_battery_rtl_pct: float = 20.0,
        log_dir: str | Path = 'logs',
    ):
        self._lock = threading.RLock()
        self.rate_hz = max(1.0, float(rate_hz))
        self.dt = 1.0 / self.rate_hz
        self.detection_confirm_frames = max(1, int(detection_confirm_frames))
        self.low_battery_rtl_pct = min(100.0, max(0.0, float(low_battery_rtl_pct)))

        # Core safety + mission queue + setpoint translator state.
        self.safety = SafetyGuard(
            min_alt_m=min_alt_m,
            max_alt_m=max_alt_m,
            max_speed_mps=max_speed_mps,
            max_geofence_radius_m=max_geofence_radius_m,
        )
        self.translator = _SimTranslatorState()
        self.sim_time = 0.0
        self.mission = MissionQueue(
            arrival_radius_m=arrival_radius_m,
            default_orbit_duration_sec=default_orbit_duration_sec,
            clock=lambda: self.sim_time,
        )

        # Configure real LLMClient (with rule-based mock transport in mock mode).
        cfg = resolve_llm_config(
            provider=llm_provider,
            base_url=llm_base_url,
            model=llm_model,
            api_key_env=llm_api_key_env,
        )
        self.llm_provider: str = cfg['provider']
        self.llm_model: str = cfg['model']
        self._mock_planner = _MockRulePlanner(max_geofence_radius_m)

        client_provider = 'ollama' if self.llm_provider == 'mock' else self.llm_provider
        self.llm = LLMClient(
            provider=client_provider,
            base_url=cfg['base_url'],
            model=self.llm_model,
            api_key_env=cfg['api_key_env'],
            timeout_sec=llm_timeout_sec,
        )
        if self.llm_provider == 'mock':
            self.llm._request = self._mock_planner.plan

        # Drone kinematics & flight state.
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.speed = 0.0
        self.yaw = 0.0  # radians NED (0 = North, pi/2 = East)
        self.armed = False
        self.mode = 'IDLE'
        self.battery_pct = 100.0
        self._battery_rtl_triggered = False
        self._rtl_phase = 'idle'  # 'return' | 'descend' | 'idle'
        self._rtl_alt_z = -10.0

        # Search / detection state.
        self.search_target: str | None = None
        self._search_target_streak = 0
        self.latest_detections: list[dict[str, Any]] = []
        self._person_pos: tuple[float, float] = (20.0, 0.0)
        self._car_pos: tuple[float, float] = (0.0, 25.0)

        # UI trail & live log ring buffer.
        self.trail: list[list[float]] = [[0.0, 0.0, 0.0]]
        self._max_trail_points = 600
        self._logs: list[dict[str, Any]] = []
        self._next_log_id = 1
        self._max_logs = 200
        self._tick_count = 0

        # Async LLM worker coordination.
        self._llm_busy = False
        self._command_seq = 0
        self._last_thought = ''
        self._last_command_text = ''

        # Background loop control.
        self._running = False
        self._thread: threading.Thread | None = None

        # JSONL flight logger.
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        self.log_path = self._log_dir / f'flight_{stamp}.jsonl'
        self._log_fp = open(self.log_path, 'a', encoding='utf-8')

        self._record_event(
            level='INFO',
            category='STATUS',
            message=f'Simulator initialized (LLM mode: {self.llm_provider}, model: {self.llm_model})',
            event='sim_started',
            payload={'llm_provider': self.llm_provider, 'llm_model': self.llm_model},
        )
        self._update_world_objects()
        self._update_detections()

    # ─── Background 10 Hz runner ────────────────────────────────────────

    def start(self) -> None:
        """Start the 10 Hz background simulation thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name='sim-engine-10hz',
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the background simulation thread and flush the JSONL log."""
        thread = None
        with self._lock:
            self._running = False
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            if self._log_fp is not None and not self._log_fp.closed:
                self._log_fp.flush()
                self._log_fp.close()

    def _run_loop(self) -> None:
        next_tick = time.monotonic()
        while True:
            with self._lock:
                if not self._running:
                    break
            self.step(self.dt)
            next_tick += self.dt
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_tick = time.monotonic()

    # ─── Public command & reset API ─────────────────────────────────────

    def send_command(self, text: str, sync: bool = True) -> dict[str, Any]:
        """Process a natural-language user command through LLMClient -> SafetyGuard -> MissionQueue.

        Args:
            text: Natural language instruction or reset keyword.
            sync: If True (default, convenient for tests), block until the LLM
                call completes and the command is applied. If False, execute
                the LLM request in a background daemon thread so HTTP handlers
                never block.
        """
        command = str(text).strip()
        if not command:
            raise ValueError('Command text must not be empty')

        if command.lower() in _RESET_COMMANDS:
            self.reset()
            return {'status': 'reset', 'command': command}

        with self._lock:
            self._command_seq += 1
            seq = self._command_seq
            self._last_command_text = command
            self._record_event(
                level='INFO',
                category='USER',
                message=f'Command: "{command}"',
                event='user_command',
                payload={'command': command},
            )

        if sync:
            return self._run_llm_command(command, seq)

        with self._lock:
            self._llm_busy = True

        worker = threading.Thread(
            target=self._llm_worker,
            args=(command, seq),
            name='sim-llm-worker',
            daemon=True,
        )
        worker.start()
        return {'status': 'accepted', 'command': command, 'seq': seq}

    def _llm_worker(self, command: str, seq: int) -> None:
        try:
            self._run_llm_command(command, seq)
        finally:
            with self._lock:
                if seq == self._command_seq:
                    self._llm_busy = False

    def _run_llm_command(self, command: str, seq: int) -> dict[str, Any]:
        with self._lock:
            self._llm_busy = True
            drone_state = self._format_drone_state()
            yolo_json = json.dumps(self.latest_detections)

        try:
            cmd = self.llm.ask(drone_state, command, yolo_json)
        except Exception as exc:
            with self._lock:
                if seq == self._command_seq:
                    self._llm_busy = False
                self._record_event(
                    level='ERROR',
                    category='ERROR',
                    message=f'LLM error: {exc}',
                    event='llm_error',
                    payload={'error': str(exc)},
                )
            return {'status': 'error', 'error': str(exc)}

        with self._lock:
            if seq != self._command_seq:
                self._record_event(
                    level='INFO',
                    category='STATUS',
                    message='Discarded stale LLM response superseded by newer command.',
                    event='llm_superseded',
                )
                return {'status': 'superseded'}

            self._llm_busy = False
            result = self.execute_command(cmd)
            return result

    def execute_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Validate and execute a parsed single action or multi-step mission envelope."""
        if not isinstance(cmd, dict):
            raise ValueError('cmd must be a dict')

        payload = dict(cmd)
        thought = payload.pop('thought', None)
        steps = payload.pop('steps', None)

        with self._lock:
            if thought:
                self._last_thought = str(thought)
                self._record_event(
                    level='INFO',
                    category='THOUGHT',
                    message=str(thought),
                    event='llm_thought',
                    payload={'thought': str(thought)},
                )

            self._record_event(
                level='INFO',
                category='LLM',
                message=f'LLM output: {json.dumps(cmd)}',
                event='llm_response',
                payload={'thought': thought, 'command': cmd},
            )

            if steps is not None:
                cleared = self.mission.clear()
                if cleared:
                    self._record_event(
                        level='INFO',
                        category='MISSION',
                        message='Previous mission cleared for new command.',
                        event='mission_cleared',
                        payload={'reason': 'new_command'},
                    )
                total = self.mission.load(steps)
                first = self.mission.advance()
                self._record_event(
                    level='INFO',
                    category='MISSION',
                    message=f'Mission started ({total} step{"s" if total != 1 else ""}).',
                    event='mission_started',
                    payload={'total': total},
                )
                if first is None:
                    self._record_event(
                        level='INFO',
                        category='MISSION',
                        message='Mission complete.',
                        event='mission_complete',
                        payload={'total': 0},
                    )
                    return {'status': 'complete', 'warnings': []}

                self._record_event(
                    level='INFO',
                    category='MISSION',
                    message=f'Step 1/{total}: {first.get("action")}',
                    event='step_started',
                    payload={'step': 1, 'total': total, 'action': first.get('action')},
                )
                res = self._apply_action(first, from_queue=True)
                res['total_steps'] = total
                return res

            return self._apply_action(payload, from_queue=False)

    def emergency_action(self, action: str) -> dict[str, Any]:
        """Immediately execute ``hold``, ``rtl``, or ``land``, bypassing the LLM."""
        act = str(action).strip().lower()
        if act not in ('hold', 'rtl', 'land'):
            raise ValueError(f'Invalid emergency action {action!r}; expected hold, rtl, or land')

        with self._lock:
            self._command_seq += 1
            self._llm_busy = False
            self._record_event(
                level='WARN',
                category='EMERGENCY',
                message=f'Emergency command triggered: {act.upper()}',
                event='emergency_command',
                payload={'action': act},
            )
            return self._apply_action({'action': act}, from_queue=False)

    def reset(self) -> dict[str, Any]:
        """Reset kinematics, battery, trail, mission queue, and LLM memory."""
        with self._lock:
            self._command_seq += 1
            self._llm_busy = False
            self.mission.clear()
            self.llm.reset_memory()

            self.x = 0.0
            self.y = 0.0
            self.z = 0.0
            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.0
            self.speed = 0.0
            self.yaw = 0.0
            self.armed = False
            self.mode = 'IDLE'
            self.battery_pct = 100.0
            self._battery_rtl_triggered = False
            self._rtl_phase = 'idle'
            self._rtl_alt_z = -10.0

            self.translator = _SimTranslatorState()
            self.search_target = None
            self._search_target_streak = 0
            self.sim_time = 0.0
            self._tick_count = 0
            self.trail = [[0.0, 0.0, 0.0]]
            self._last_thought = ''
            self._last_command_text = ''

            self._update_world_objects()
            self._update_detections()
            self._record_event(
                level='INFO',
                category='STATUS',
                message='Simulation reset to home (0, 0, 0).',
                event='reset',
            )
            return self.get_state()

    # ─── Action translation & SafetyGuard integration ───────────────────

    def _apply_action(self, cmd: dict[str, Any], from_queue: bool) -> dict[str, Any]:
        safe_cmd, warnings = self.safety.validate(cmd)
        action = safe_cmd.get('action', 'hold')

        if warnings:
            for warning in warnings:
                self._record_event(
                    level='WARN',
                    category='SAFETY',
                    message=warning,
                    event='safety_warning',
                    payload={
                        'warning': warning,
                        'original_action': cmd.get('action'),
                        'sanitized_command': safe_cmd,
                    },
                )

        # Clear remaining mission on direct LLM commands, or if a terminal
        # action leaves trailing queued steps behind it.
        if not from_queue:
            if not self.mission.is_empty():
                self.mission.clear()
                self._record_event(
                    level='INFO',
                    category='MISSION',
                    message='Mission queue cleared by new command.',
                    event='mission_cleared',
                    payload={'reason': action if action in ('hold', 'land', 'rtl') else 'new_llm_command'},
                )
        elif action in ('hold', 'land', 'rtl') and self.mission.pending_count > 0:
            self.mission.clear()
            self._record_event(
                level='INFO',
                category='MISSION',
                message=f'Remaining steps cleared after {action}.',
                event='mission_cleared',
                payload={'reason': action},
            )

        if action in ('arm_offboard', 'takeoff'):
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None
            self._search_target_streak = 0
            if not self.armed:
                self.translator.target_x = self.x
                self.translator.target_y = self.y
            if action == 'takeoff':
                self.translator.target_z = -abs(float(safe_cmd.get('alt', 10.0)))
            elif 'alt_z' in safe_cmd:
                self.translator.target_z = -abs(float(safe_cmd['alt_z']))
            self.armed = True
            self.mode = 'OFFBOARD'
            self._rtl_phase = 'idle'

        elif action == 'position_ned':
            self.translator.target_x = float(safe_cmd.get('x', self.translator.target_x))
            self.translator.target_y = float(safe_cmd.get('y', self.translator.target_y))
            self.translator.target_z = float(safe_cmd.get('z', self.translator.target_z))
            yaw = safe_cmd.get('yaw_rad')
            self.translator.target_yaw = float(yaw) if yaw is not None else float('nan')
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None
            self._search_target_streak = 0
            self._rtl_phase = 'idle'
            if self.armed:
                self.mode = 'OFFBOARD'

        elif action == 'goto':
            lat = float(safe_cmd.get('lat', self.translator.home_lat))
            lon = float(safe_cmd.get('lon', self.translator.home_lon))
            alt = float(safe_cmd.get('alt', abs(self.translator.target_z)))
            n, e, d = self.translator.gps_to_local(lat, lon, alt)
            self.translator.target_x = n
            self.translator.target_y = e
            self.translator.target_z = d
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None
            self._search_target_streak = 0
            self._rtl_phase = 'idle'
            if self.armed:
                self.mode = 'OFFBOARD'

        elif action == 'orbit':
            self.translator.orbit_radius = float(safe_cmd.get('radius', 20.0))
            self.translator.orbit_speed = float(safe_cmd.get('speed', 5.0))
            self.translator.orbit_angle = 0.0
            self.translator.square_active = False
            if 'cx' in safe_cmd:
                self.translator.orbit_center_x = float(safe_cmd['cx'])
                self.translator.orbit_center_y = float(safe_cmd['cy'])
                self.translator.orbit_alt_z = float(
                    safe_cmd.get('alt_z', self.translator.target_z)
                )
            else:
                lat = float(safe_cmd.get('lat', self.translator.home_lat))
                lon = float(safe_cmd.get('lon', self.translator.home_lon))
                alt = float(safe_cmd.get('alt', abs(self.translator.target_z)))
                n, e, _ = self.translator.gps_to_local(lat, lon, alt)
                self.translator.orbit_center_x = n
                self.translator.orbit_center_y = e
                self.translator.orbit_alt_z = -abs(alt)

            self.translator.target_x = (
                self.translator.orbit_center_x + self.translator.orbit_radius
            )
            self.translator.target_y = self.translator.orbit_center_y
            self.translator.target_z = self.translator.orbit_alt_z
            self.translator.orbiting = True
            self.search_target = safe_cmd.get('target_class') or None
            self._search_target_streak = 0
            self._rtl_phase = 'idle'
            if self.armed:
                self.mode = 'ORBIT'

        elif action in ('square_survey', 'square'):
            side = float(safe_cmd.get('side', 10.0))
            speed = float(safe_cmd.get('speed', 2.0))
            loops = max(1, int(safe_cmd.get('loops', 1)))
            if 'alt_z' in safe_cmd:
                alt_z = float(safe_cmd['alt_z'])
            else:
                alt_z = -abs(float(safe_cmd.get('alt', abs(self.translator.target_z))))
            cx = self.translator.target_x
            cy = self.translator.target_y
            half = side / 2.0
            self.translator.square_waypoints = [
                (cx + half, cy + half),
                (cx + half, cy - half),
                (cx - half, cy - half),
                (cx - half, cy + half),
            ]
            self.translator.square_wp_index = 0
            self.translator.square_alt_z = alt_z
            self.translator.square_speed = speed
            self.translator.square_loops = loops
            self.translator.square_loops_done = 0
            self.translator.square_active = True
            self.translator.orbiting = False
            self.search_target = None
            self._search_target_streak = 0
            self._rtl_phase = 'idle'
            self.translator.target_x = self.translator.square_waypoints[0][0]
            self.translator.target_y = self.translator.square_waypoints[0][1]
            self.translator.target_z = alt_z
            if self.armed:
                self.mode = 'SQUARE'

        elif action == 'set_speed':
            spd = float(safe_cmd.get('speed', 5.0))
            self.translator.target_speed = spd
            self.translator.orbit_speed = spd

        elif action == 'set_heading':
            heading_deg = float(safe_cmd.get('heading_deg', safe_cmd.get('heading', 0.0)))
            self.translator.target_yaw = math.radians(heading_deg)

        elif action in ('look_at_gps', 'look_at'):
            lat = float(safe_cmd.get('lat', self.translator.home_lat))
            lon = float(safe_cmd.get('lon', self.translator.home_lon))
            alt = float(safe_cmd.get('alt', 0.0))
            n, e, _ = self.translator.gps_to_local(lat, lon, alt)
            self.translator.target_yaw = math.atan2(e - self.y, n - self.x)

        elif action == 'land':
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None
            self._search_target_streak = 0
            self._rtl_phase = 'idle'
            if self.armed and self.z < -0.05:
                self.translator.target_x = self.x
                self.translator.target_y = self.y
                self.translator.target_z = 0.0
                self.mode = 'LANDING'
            else:
                self.armed = False
                self.mode = 'IDLE'

        elif action == 'rtl':
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None
            self._search_target_streak = 0
            if self.armed and (self.z < -0.05 or math.hypot(self.x, self.y) > 0.5):
                self._rtl_alt_z = min(self.z, -10.0) if self.z < -0.5 else -10.0
                self._rtl_phase = 'return'
                self.translator.target_x = 0.0
                self.translator.target_y = 0.0
                self.translator.target_z = self._rtl_alt_z
                self.mode = 'RTL'
            else:
                self._rtl_phase = 'idle'
                self.armed = False
                self.mode = 'IDLE'

        elif action == 'hold':
            was_pattern = (
                self.translator.orbiting
                or self.translator.square_active
                or self.mode in ('LANDING', 'RTL')
            )
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None
            self._search_target_streak = 0
            self._rtl_phase = 'idle'
            if was_pattern:
                self.translator.target_x = self.x
                self.translator.target_y = self.y
                self.translator.target_z = self.z
            if self.armed:
                self.mode = 'OFFBOARD'
            else:
                self.mode = 'IDLE'

        self._record_event(
            level='INFO',
            category='STATUS',
            message=(
                f'Action "{action}" -> mode={self.mode}, '
                f'target=({self.translator.target_x:.1f}, '
                f'{self.translator.target_y:.1f}, {self.translator.target_z:.1f})'
            ),
            event='action_applied',
            payload={
                'action': action,
                'mode': self.mode,
                'target': [
                    self.translator.target_x,
                    self.translator.target_y,
                    self.translator.target_z,
                ],
            },
        )
        return {'status': 'ok', 'action': action, 'command': safe_cmd, 'warnings': warnings}

    # ─── Simulation tick (10 Hz) ────────────────────────────────────────

    def step(self, dt: float | None = None) -> dict[str, Any]:
        """Advance simulation kinematics, detections, battery, and mission queue by ``dt`` s."""
        step_dt = self.dt if dt is None else float(dt)
        if step_dt <= 0.0:
            raise ValueError('dt must be positive')

        with self._lock:
            self.sim_time += step_dt
            self._tick_count += 1

            self._step_kinematics(step_dt)
            self._step_battery(step_dt)
            self._update_world_objects()
            self._update_detections()
            self._check_search_target()
            self._check_mission_queue()

            # Record trail when position shifted meaningfully or every 5 ticks while airborne.
            last_pt = self.trail[-1]
            if (
                math.dist((self.x, self.y, self.z), (last_pt[0], last_pt[1], last_pt[2])) >= 0.3
                or (self.armed and self._tick_count % 10 == 0)
            ):
                self.trail.append([round(self.x, 3), round(self.y, 3), round(self.z, 3)])
                if len(self.trail) > self._max_trail_points:
                    self.trail = self.trail[-self._max_trail_points:]

            # Log 1 Hz telemetry snapshots to JSONL while armed.
            if self.armed and self._tick_count % max(1, round(self.rate_hz)) == 0:
                self._write_jsonl({
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                    'sim_time': round(self.sim_time, 3),
                    'event': 'telemetry',
                    'position': [round(self.x, 3), round(self.y, 3), round(self.z, 3)],
                    'yaw_rad': round(self.yaw, 4),
                    'speed_mps': round(self.speed, 3),
                    'armed': self.armed,
                    'mode': self.mode,
                    'battery_pct': round(self.battery_pct, 2),
                    'detections': self.latest_detections,
                })

            return self.get_state()

    def _step_kinematics(self, dt: float) -> None:
        if not self.armed:
            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.0
            self.speed = 0.0
            self.mode = 'IDLE'
            return

        desired_yaw: float | None = None
        move_speed = self.translator.target_speed

        if self.mode == 'ORBIT' and self.translator.orbiting:
            angular_vel = self.translator.orbit_speed / max(self.translator.orbit_radius, 1.0)
            self.translator.orbit_angle += angular_vel * dt
            sp_x = (
                self.translator.orbit_center_x
                + self.translator.orbit_radius * math.cos(self.translator.orbit_angle)
            )
            sp_y = (
                self.translator.orbit_center_y
                + self.translator.orbit_radius * math.sin(self.translator.orbit_angle)
            )
            sp_z = self.translator.orbit_alt_z
            self.translator.target_x = sp_x
            self.translator.target_y = sp_y
            self.translator.target_z = sp_z
            desired_yaw = math.atan2(
                self.translator.orbit_center_y - sp_y,
                self.translator.orbit_center_x - sp_x,
            )
            orbit_gap = math.sqrt((sp_x - self.x) ** 2 + (sp_y - self.y) ** 2 + (sp_z - self.z) ** 2)
            if orbit_gap > max(1.0, self.translator.orbit_speed * dt * 2.0):
                move_speed = min(
                    self.safety.max_speed_mps,
                    max(self.translator.orbit_speed * 1.4, self.translator.target_speed),
                )
            else:
                move_speed = self.translator.orbit_speed

        elif self.mode == 'SQUARE' and self.translator.square_active:
            sp_x = self.translator.target_x
            sp_y = self.translator.target_y
            sp_z = self.translator.square_alt_z
            move_speed = self.translator.square_speed

        elif self.mode == 'RTL':
            if self._rtl_phase == 'return':
                sp_x = 0.0
                sp_y = 0.0
                sp_z = self._rtl_alt_z
                if math.hypot(self.x, self.y) < 0.5 and abs(self.z - self._rtl_alt_z) < 0.5:
                    self._rtl_phase = 'descend'
                    sp_z = 0.0
            else:
                sp_x = 0.0
                sp_y = 0.0
                sp_z = 0.0
                move_speed = min(self.translator.target_speed, 3.0)
            self.translator.target_x = sp_x
            self.translator.target_y = sp_y
            self.translator.target_z = sp_z

        elif self.mode == 'LANDING':
            sp_x = self.translator.target_x
            sp_y = self.translator.target_y
            sp_z = 0.0
            move_speed = min(self.translator.target_speed, 2.5)

        else:
            sp_x = self.translator.target_x
            sp_y = self.translator.target_y
            sp_z = self.translator.target_z

        dx = sp_x - self.x
        dy = sp_y - self.y
        dz = sp_z - self.z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        max_step = max(0.1, move_speed) * dt

        if dist <= 1e-6:
            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.0
            self.speed = 0.0
        elif dist <= max_step:
            self.x = sp_x
            self.y = sp_y
            self.z = min(0.0, sp_z)
            self.vx = dx / dt
            self.vy = dy / dt
            self.vz = dz / dt
            self.speed = math.sqrt(self.vx * self.vx + self.vy * self.vy + self.vz * self.vz)
        else:
            scale = max_step / dist
            self.vx = (dx / dist) * move_speed
            self.vy = (dy / dist) * move_speed
            self.vz = (dz / dist) * move_speed
            self.x += dx * scale
            self.y += dy * scale
            self.z = min(0.0, self.z + dz * scale)
            self.speed = move_speed

        # Smooth yaw integration.
        if desired_yaw is None:
            if not math.isnan(self.translator.target_yaw):
                desired_yaw = self.translator.target_yaw
            elif math.hypot(dx, dy) > 0.5:
                desired_yaw = math.atan2(dy, dx)

        if desired_yaw is not None:
            yaw_err = _wrap_angle(desired_yaw - self.yaw)
            max_yaw_step = math.radians(120.0) * dt
            if abs(yaw_err) <= max_yaw_step:
                self.yaw = _wrap_angle(desired_yaw)
            else:
                self.yaw = _wrap_angle(self.yaw + math.copysign(max_yaw_step, yaw_err))

        # Square waypoint progress check (matches CommandTranslator.update_position).
        was_square = self.translator.square_active
        self.translator.update_position(self.x, self.y, self.z)
        if was_square and not self.translator.square_active and self.mode == 'SQUARE':
            self.mode = 'OFFBOARD'

        # Touchdown transition for LANDING and RTL.
        if self.mode == 'LANDING' and abs(self.z) <= 0.05:
            self.z = 0.0
            self.vx = self.vy = self.vz = 0.0
            self.speed = 0.0
            self.armed = False
            self.mode = 'IDLE'
            self._record_event(
                level='INFO',
                category='STATUS',
                message='Landed and disarmed.',
                event='landed',
            )
        elif self.mode == 'RTL' and self._rtl_phase == 'descend' and abs(self.z) <= 0.05:
            self.x = 0.0
            self.y = 0.0
            self.z = 0.0
            self.vx = self.vy = self.vz = 0.0
            self.speed = 0.0
            self.armed = False
            self.mode = 'IDLE'
            self._rtl_phase = 'idle'
            self._record_event(
                level='INFO',
                category='STATUS',
                message='RTL complete: landed at home (0, 0) and disarmed.',
                event='rtl_complete',
            )

    def _step_battery(self, dt: float) -> None:
        if not self.armed:
            return
        climb_rate = max(0.0, -self.vz)
        drain_rate_pct_per_sec = 0.08 + 0.015 * self.speed + 0.02 * climb_rate
        self.battery_pct = max(0.0, self.battery_pct - drain_rate_pct_per_sec * dt)

        if (
            not self._battery_rtl_triggered
            and 0.0 < self.battery_pct < self.low_battery_rtl_pct
            and self.mode not in ('RTL', 'LANDING')
        ):
            self._battery_rtl_triggered = True
            self._record_event(
                level='WARN',
                category='SAFETY',
                message=(
                    f'LOW BATTERY FAILSAFE: {self.battery_pct:.1f}% < '
                    f'{self.low_battery_rtl_pct:.1f}% — triggering RTL'
                ),
                event='low_battery_rtl',
                payload={'battery_pct': round(self.battery_pct, 2)},
            )
            if not self.mission.is_empty():
                self.mission.clear()
                self._record_event(
                    level='INFO',
                    category='MISSION',
                    message='Mission queue cleared due to low battery.',
                    event='mission_cleared',
                    payload={'reason': 'low_battery'},
                )
            self._apply_action({'action': 'rtl'}, from_queue=False)

    def _update_world_objects(self) -> None:
        """Update world actors matching ``worlds/aeromind_demo.sdf``."""
        t_mod = self.sim_time % 16.0
        if t_mod < 4.0:
            person_y = 0.5 * t_mod
        elif t_mod < 8.0:
            person_y = 2.0 - 0.5 * (t_mod - 4.0)
        elif t_mod < 12.0:
            person_y = -0.5 * (t_mod - 8.0)
        else:
            person_y = -2.0 + 0.5 * (t_mod - 12.0)
        self._person_pos = (20.0, person_y)
        self._car_pos = (0.0, 25.0)

    def _update_detections(self) -> None:
        """Emit mock YOLO detections for objects within 25 m and inside camera view."""
        detections: list[dict[str, Any]] = []
        world_objects = (
            ('person', self._person_pos[0], self._person_pos[1], 0.91, 1.8),
            ('car', self._car_pos[0], self._car_pos[1], 0.86, 6.5),
        )
        airborne = abs(self.z) >= 2.0
        for cls_name, ox, oy, base_conf, nominal_size in world_objects:
            dx = ox - self.x
            dy = oy - self.y
            horiz_dist = math.hypot(dx, dy)
            if horiz_dist > YOLO_MAX_RANGE_M:
                continue

            if horiz_dist < 1e-6:
                angle_diff = 0.0
            else:
                bearing = math.atan2(dy, dx)
                angle_diff = _wrap_angle(bearing - self.yaw)

            in_forward_cone = abs(angle_diff) <= YOLO_HALF_FOV_RAD
            in_nadir_view = airborne and horiz_dist <= YOLO_NADIR_RADIUS_M
            if not (in_forward_cone or in_nadir_view):
                continue

            if in_forward_cone:
                bbox_cx = max(0.05, min(0.95, 0.5 + angle_diff / math.radians(90.0)))
                bbox_cy = max(0.25, min(0.85, 0.5 + min(abs(self.z), 30.0) / 100.0))
            else:
                bbox_cx = 0.5
                bbox_cy = 0.72

            slant_dist = math.sqrt(horiz_dist * horiz_dist + self.z * self.z)
            bbox_area = max(0.008, min(0.35, nominal_size / max(slant_dist * slant_dist * 0.2, 10.0)))
            conf_penalty = 0.08 * (horiz_dist / YOLO_MAX_RANGE_M)
            confidence = round(max(0.55, base_conf - conf_penalty), 2)

            detections.append({
                'class': cls_name,
                'confidence': confidence,
                'bbox_center': [round(bbox_cx, 2), round(bbox_cy, 2)],
                'bbox_area': round(bbox_area, 4),
            })

        self.latest_detections = detections

    def _check_search_target(self) -> None:
        """Mirror brain_node consecutive-frame target confirmation during search orbit."""
        if not (self.translator.orbiting and self.search_target):
            self._search_target_streak = 0
            return

        detected_classes = {d['class'] for d in self.latest_detections}
        if self.search_target in detected_classes:
            self._search_target_streak += 1
        else:
            self._search_target_streak = 0
            return

        if self._search_target_streak < self.detection_confirm_frames:
            return

        target_class = self.search_target
        self._search_target_streak = 0
        self.translator.orbiting = False
        self.translator.square_active = False
        self.search_target = None
        self.mode = 'OFFBOARD' if self.armed else 'IDLE'

        mission_cleared = not self.mission.is_empty()
        self.mission.clear()

        current_alt = abs(self.z)
        hover_alt_z = -max(5.0, current_alt * 0.4)
        target_x = self.x
        target_y = self.y
        target_yaw = float('nan')

        target_obj = next(
            (d for d in self.latest_detections if d.get('class') == target_class),
            None,
        )
        if target_obj:
            bbox_cx = max(0.1, min(0.9, float(target_obj['bbox_center'][0])))
            bearing_offset = (bbox_cx - 0.5) * math.radians(90.0)
            target_yaw = _wrap_angle(self.yaw + bearing_offset)
            move_dist = min(current_alt * 0.3, 8.0)
            target_x = self.x + move_dist * math.cos(target_yaw)
            target_y = self.y + move_dist * math.sin(target_yaw)

        self.translator.target_x = target_x
        self.translator.target_y = target_y
        self.translator.target_z = hover_alt_z
        self.translator.target_yaw = target_yaw

        if mission_cleared:
            self._record_event(
                level='INFO',
                category='MISSION',
                message='Search mission cleared after target acquisition.',
                event='mission_cleared',
                payload={'reason': 'target_found'},
            )
        self._record_event(
            level='INFO',
            category='TARGET',
            message=(
                f'TARGET FOUND: "{target_class}" confirmed! '
                f'Descending to {abs(hover_alt_z):.1f} m AGL at '
                f'NED=({target_x:.1f}, {target_y:.1f}).'
            ),
            event='target_found',
            payload={
                'target_class': target_class,
                'target_x': round(target_x, 2),
                'target_y': round(target_y, 2),
                'hover_alt_z': round(hover_alt_z, 2),
            },
        )

    def _check_mission_queue(self) -> None:
        active = self.mission.active_step
        if active is None:
            return

        completed_action = active.get('action')
        step_number = self.mission.completed_steps + 1
        total = self.mission.total_steps
        elapsed = self.mission.active_elapsed_sec

        if not self.mission.check_completion(
            (self.x, self.y, self.z), self.translator, elapsed
        ):
            return

        self._record_event(
            level='INFO',
            category='MISSION',
            message=f'Step {step_number}/{total} completed: {completed_action}',
            event='step_completed',
            payload={'step': step_number, 'total': total, 'action': completed_action},
        )

        next_step = self.mission.active_step
        if next_step is None:
            self._record_event(
                level='INFO',
                category='MISSION',
                message=f'Mission complete ({total} step{"s" if total != 1 else ""}).',
                event='mission_complete',
                payload={'total': total},
            )
            return

        next_action = next_step.get('action')
        self._record_event(
            level='INFO',
            category='MISSION',
            message=f'Step {step_number + 1}/{total} started: {next_action}',
            event='step_started',
            payload={'step': step_number + 1, 'total': total, 'action': next_action},
        )
        self._apply_action(next_step, from_queue=True)

    # ─── Telemetry formatting & state export ────────────────────────────

    def _current_gps(self) -> tuple[float, float, float]:
        lat = self.translator.home_lat + self.x / 111_139.0
        lon = self.translator.home_lon + self.y / (
            111_139.0 * math.cos(math.radians(self.translator.home_lat))
        )
        alt_msl = self.translator.home_alt - self.z
        return lat, lon, alt_msl

    def _format_drone_state(self) -> str:
        """Format telemetry into the prompt string expected by LLMClient."""
        lat, lon, alt_msl = self._current_gps()
        voltage = 14.0 + 2.8 * (self.battery_pct / 100.0)
        lines = [
            f'GPS: lat={lat:.6f}, lon={lon:.6f}, alt={alt_msl:.1f}m MSL, fix=3',
            f'Local position (NED): x={self.x:.1f}m, y={self.y:.1f}m, z={self.z:.1f}m',
            f'Velocity (NED): vx={self.vx:.1f}, vy={self.vy:.1f}, vz={self.vz:.1f} m/s',
            f'Battery: {self.battery_pct:.0f}% ({voltage:.1f}V)',
            f'Armed: {self.armed} (mode={self.mode})',
            (
                f'Home GPS (NED origin): lat={self.translator.home_lat:.6f}, '
                f'lon={self.translator.home_lon:.6f}, alt={self.translator.home_alt:.1f}m MSL'
            ),
            f'Orbiting: {self.translator.orbiting}',
        ]
        if self.search_target:
            lines.append(f'Search mode: actively scanning for "{self.search_target}"')
        lines.append(
            f'Current target (NED): x={self.translator.target_x:.1f}, '
            f'y={self.translator.target_y:.1f}, z={self.translator.target_z:.1f}'
        )
        active = self.mission.active_step
        if active is not None:
            lines.append(
                f'Mission: step {self.mission.completed_steps + 1}/'
                f'{self.mission.total_steps} active ({active.get("action")}), '
                f'{self.mission.pending_count} pending'
            )
        else:
            lines.append('Mission: idle')
        return '\n'.join(lines)

    def get_state(self) -> dict[str, Any]:
        """Return a thread-safe JSON-serializable snapshot of simulator state."""
        with self._lock:
            active_step = self.mission.active_step
            pending_steps = list(self.mission.pending_steps)
            if active_step is not None:
                step_num = self.mission.completed_steps + 1
                queue_label = (
                    f'Step {step_num}/{self.mission.total_steps}: '
                    f'{active_step.get("action")}'
                )
            else:
                queue_label = 'Idle (0 pending)'

            detected_classes = {d['class'] for d in self.latest_detections}
            heading_deg = (math.degrees(self.yaw) % 360.0)

            return {
                'sim_time': round(self.sim_time, 2),
                'position': {
                    'x': round(self.x, 3),
                    'y': round(self.y, 3),
                    'z': round(self.z, 3),
                    'alt_agl': round(max(0.0, -self.z), 2),
                },
                'velocity': {
                    'vx': round(self.vx, 2),
                    'vy': round(self.vy, 2),
                    'vz': round(self.vz, 2),
                    'speed': round(self.speed, 2),
                    'target_speed': round(self.translator.target_speed, 2),
                },
                'yaw_rad': round(self.yaw, 4),
                'heading_deg': round(heading_deg, 1),
                'armed': self.armed,
                'mode': self.mode,
                'battery_pct': round(self.battery_pct, 2),
                'llm_provider': self.llm_provider,
                'llm_model': self.llm_model,
                'llm_busy': self._llm_busy,
                'last_thought': self._last_thought,
                'last_command': self._last_command_text,
                'geofence_radius_m': self.safety.max_geofence_radius_m,
                'home': {
                    'x': 0.0,
                    'y': 0.0,
                    'lat': self.translator.home_lat,
                    'lon': self.translator.home_lon,
                    'alt': self.translator.home_alt,
                },
                'target': {
                    'x': round(self.translator.target_x, 2),
                    'y': round(self.translator.target_y, 2),
                    'z': round(self.translator.target_z, 2),
                },
                'orbit': {
                    'active': self.translator.orbiting,
                    'cx': round(self.translator.orbit_center_x, 2),
                    'cy': round(self.translator.orbit_center_y, 2),
                    'radius': round(self.translator.orbit_radius, 2),
                    'alt_z': round(self.translator.orbit_alt_z, 2),
                    'target_class': self.search_target,
                },
                'square': {
                    'active': self.translator.square_active,
                    'waypoints': [
                        [round(wx, 2), round(wy, 2)]
                        for wx, wy in self.translator.square_waypoints
                    ],
                    'wp_index': self.translator.square_wp_index,
                    'loops': self.translator.square_loops,
                    'loops_done': self.translator.square_loops_done,
                },
                'mission': {
                    'active_step': active_step,
                    'pending_steps': pending_steps,
                    'completed_steps': self.mission.completed_steps,
                    'total_steps': self.mission.total_steps,
                    'pending_count': self.mission.pending_count,
                    'status_label': queue_label,
                },
                'world_objects': [
                    {
                        'class': 'person',
                        'x': round(self._person_pos[0], 2),
                        'y': round(self._person_pos[1], 2),
                        'detected': 'person' in detected_classes,
                    },
                    {
                        'class': 'car',
                        'x': round(self._car_pos[0], 2),
                        'y': round(self._car_pos[1], 2),
                        'detected': 'car' in detected_classes,
                    },
                ],
                'detections': list(self.latest_detections),
                'trail': [list(pt) for pt in self.trail],
                'logs': list(self._logs),
                'log_file': str(self.log_path),
            }

    # ─── Logging helpers ────────────────────────────────────────────────

    def _record_event(
        self,
        level: str,
        category: str,
        message: str,
        event: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        wall_time = datetime.now(timezone.utc).strftime('%H:%M:%S')
        entry = {
            'id': self._next_log_id,
            'sim_time': round(self.sim_time, 2),
            'wall_time': wall_time,
            'level': level,
            'category': category,
            'message': message,
        }
        self._next_log_id += 1
        self._logs.append(entry)
        if len(self._logs) > self._max_logs:
            self._logs = self._logs[-self._max_logs:]

        record: dict[str, Any] = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'sim_time': round(self.sim_time, 3),
            'event': event,
            'level': level,
            'category': category,
            'message': message,
        }
        if payload:
            record['data'] = payload
        self._write_jsonl(record)

    def _write_jsonl(self, record: dict[str, Any]) -> None:
        if self._log_fp is not None and not self._log_fp.closed:
            self._log_fp.write(json.dumps(record) + '\n')
            self._log_fp.flush()
