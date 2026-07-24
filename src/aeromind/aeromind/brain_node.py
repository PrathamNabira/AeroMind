#!/usr/bin/env python3
"""Brain Node — the main orchestrator for AeroMind.

This node:
1. Subscribes to PX4 telemetry (odometry, GPS, status, battery)
2. Subscribes to YOLO detections
3. Accepts user natural language commands
4. Calls the configured LLM provider for decision-making (throttled, not every frame)
5. Executes multi-step LLM missions through a sequential MissionQueue
6. Translates LLM commands to PX4 setpoints
7. Publishes offboard control at 10Hz continuously
"""

import json
import math
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleOdometry,
    SensorGps,
    VehicleStatus,
    BatteryStatus,
)

from aeromind.llm_client import LLMClient
from aeromind.command_translator import CommandTranslator
from aeromind.mission_queue import MissionQueue
from aeromind.safety_guard import SafetyGuard


class BrainNode(Node):
    def __init__(self):
        super().__init__('brain_node')

        # Parameters
        self.declare_parameter('llm_interval_sec', 7.0)
        self.declare_parameter('offboard_rate_hz', 10.0)
        self.declare_parameter('llm_provider', 'ollama')
        self.declare_parameter('llm_base_url', '')
        self.declare_parameter('llm_model', '')
        self.declare_parameter('llm_api_key_env', 'OPENAI_API_KEY')
        self.declare_parameter('llm_timeout_sec', 30.0)
        # Legacy aliases, used when llm_base_url / llm_model are empty.
        self.declare_parameter('ollama_url', 'http://localhost:11434')
        self.declare_parameter('ollama_model', 'qwen2.5:7b')
        self.declare_parameter('detection_confirm_frames', 3)
        self.declare_parameter('auto_replan_on_detection', False)
        self.declare_parameter('low_battery_rtl_pct', 0.20)
        self.declare_parameter('safety_min_alt_m', 5.0)
        self.declare_parameter('safety_max_alt_m', 120.0)
        self.declare_parameter('safety_max_speed_mps', 10.0)
        self.declare_parameter('safety_max_geofence_radius_m', 250.0)
        self.declare_parameter('mission_check_interval_sec', 0.5)
        self.declare_parameter('mission_arrival_radius_m', 1.5)
        self.declare_parameter('mission_orbit_duration_sec', 60.0)

        self.llm_interval = self.get_parameter('llm_interval_sec').value
        offboard_rate = self.get_parameter('offboard_rate_hz').value
        self.offboard_period = 1.0 / offboard_rate
        llm_provider = str(self.get_parameter('llm_provider').value).strip().lower()
        llm_base_url = str(self.get_parameter('llm_base_url').value).strip()
        llm_model = str(self.get_parameter('llm_model').value).strip()
        if not llm_base_url and llm_provider == 'ollama':
            llm_base_url = str(self.get_parameter('ollama_url').value)
        if not llm_model:
            llm_model = str(self.get_parameter('ollama_model').value)
        llm_api_key_env = str(
            self.get_parameter('llm_api_key_env').value
        ).strip()
        llm_timeout = float(self.get_parameter('llm_timeout_sec').value)
        self.detection_confirm_frames = max(
            1, int(self.get_parameter('detection_confirm_frames').value)
        )
        self.auto_replan_on_detection = bool(
            self.get_parameter('auto_replan_on_detection').value
        )
        self.low_battery_rtl_pct = min(
            1.0, max(0.0, float(self.get_parameter('low_battery_rtl_pct').value))
        )
        self.mission_check_interval = max(
            0.1,
            float(self.get_parameter('mission_check_interval_sec').value),
        )

        # Initialize components
        self.llm = LLMClient(
            provider=llm_provider,
            base_url=llm_base_url or None,
            model=llm_model,
            api_key_env=llm_api_key_env,
            timeout_sec=llm_timeout,
        )
        self.translator = CommandTranslator()
        self.mission = MissionQueue(
            arrival_radius_m=float(
                self.get_parameter('mission_arrival_radius_m').value
            ),
            default_orbit_duration_sec=float(
                self.get_parameter('mission_orbit_duration_sec').value
            ),
        )
        self._mission_step_started = 0.0
        self.safety = SafetyGuard(
            min_alt_m=float(self.get_parameter('safety_min_alt_m').value),
            max_alt_m=float(self.get_parameter('safety_max_alt_m').value),
            max_speed_mps=float(self.get_parameter('safety_max_speed_mps').value),
            max_geofence_radius_m=float(
                self.get_parameter('safety_max_geofence_radius_m').value
            ),
        )

        # State
        self.current_command = ''
        self.latest_detections = '[]'
        self.odometry = None
        self.gps = None
        self.vehicle_status = None
        self.battery = None
        self.last_llm_call = 0.0
        self.last_detection_classes = set()
        self.armed = False
        self.offboard_active = False
        # Object to search for during orbit (set from LLM orbit target_class field)
        self.search_target: str | None = None
        self._search_target_streak = 0

        # Guards translator/state shared with the LLM worker thread. Never hold
        # this lock during network I/O or logging; the 10 Hz loop needs it only
        # for the short setpoint snapshot below.
        self._state_lock = threading.Lock()
        self._llm_busy = False
        self._llm_pending = False
        self._reset_memory_pending = False
        self._battery_rtl_triggered = False

        # QoS for PX4 topics (best-effort, volatile — matches PX4 uXRCE-DDS)
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # --- Subscribers ---

        # PX4 telemetry
        self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry',
            self._odom_cb, px4_qos,
        )
        self.create_subscription(
            SensorGps, '/fmu/out/vehicle_gps_position',
            self._gps_cb, px4_qos,
        )
        self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status',
            self._status_cb, px4_qos,
        )
        self.create_subscription(
            BatteryStatus, '/fmu/out/battery_status',
            self._battery_cb, px4_qos,
        )

        # YOLO detections
        self.create_subscription(
            String, '/yolo/detections',
            self._yolo_cb, 10,
        )

        # User commands
        self.create_subscription(
            String, '/user_command',
            self._user_cmd_cb, 10,
        )

        # --- Publishers ---
        self.offboard_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', 10,
        )
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', 10,
        )
        self.command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', 10,
        )
        self.status_pub = self.create_publisher(
            String, '/drone/status', 10,
        )

        # --- Timers ---

        # 10Hz offboard control loop (MUST be continuous for PX4 OFFBOARD mode)
        self.create_timer(self.offboard_period, self._offboard_loop)

        # LLM decision timer
        self.create_timer(self.llm_interval, self._llm_decision_tick)

        # Mission step completion checks. Kept out of the offboard loop so the
        # PX4 heartbeat never waits on queue state or logging.
        self.create_timer(self.mission_check_interval, self._mission_tick)

        self.get_logger().info('Brain node started. Waiting for user command on /user_command ...')

    # ─── Subscriber callbacks ──────────────────────────────────────────

    def _odom_cb(self, msg: VehicleOdometry):
        with self._state_lock:
            self.odometry = msg
            pos = msg.position
            self.translator.update_position(pos[0], pos[1], pos[2])
            # Fallback: if vehicle_status is not arriving and the drone is more
            # than 2 m above home, it must be airborne and therefore armed.
            if self.vehicle_status is None and abs(float(pos[2])) > 2.0:
                self.armed = True

    def _gps_cb(self, msg: SensorGps):
        new_home = None
        with self._state_lock:
            self.gps = msg
            # Set home position on first GPS fix
            if not self.translator.home_set and msg.fix_type >= 3:
                lat = msg.latitude_deg
                lon = msg.longitude_deg
                alt = msg.altitude_msl_m
                self.translator.set_home(lat, lon, alt)
                new_home = (lat, lon, alt)

        if new_home is not None:
            lat, lon, alt = new_home
            self.get_logger().info(
                f'Home set: lat={lat:.6f}, lon={lon:.6f}, alt={alt:.1f}m'
            )

    def _status_cb(self, msg: VehicleStatus):
        with self._state_lock:
            self.vehicle_status = msg
            self.armed = msg.arming_state == 2  # ARMED

    def _battery_cb(self, msg: BatteryStatus):
        extra_msgs = []
        low_battery = False
        mission_cleared = False
        with self._state_lock:
            self.battery = msg
            remaining = float(msg.remaining)
            low_battery = (
                not self._battery_rtl_triggered
                and 0.0 < remaining < self.low_battery_rtl_pct
                and self.armed
            )
            if low_battery:
                # Latch so repeated battery messages cannot spam RTL.
                self._battery_rtl_triggered = True
                self.search_target = None
                self._search_target_streak = 0
                mission_cleared = not self.mission.is_empty()
                self.mission.clear()
                extra_msgs = self.translator.process_command({'action': 'rtl'})

        if low_battery:
            self.get_logger().warn(
                f'LOW BATTERY FAILSAFE: {remaining * 100:.1f}% < '
                f'{self.low_battery_rtl_pct * 100:.1f}% while armed — '
                'triggering RTL'
            )
            if mission_cleared:
                self._publish_status('mission_cleared', reason='low_battery')
            ts = int(self.get_clock().now().nanoseconds / 1000)
            for _, cmd_msg in extra_msgs:
                cmd_msg.timestamp = ts
                self.command_pub.publish(cmd_msg)

    def _yolo_cb(self, msg: String):
        try:
            detections = json.loads(msg.data)
            new_classes = {d['class'] for d in detections}
        except (json.JSONDecodeError, KeyError):
            new_classes = set()
            detections = []

        target_confirmed = False
        target_present = False
        target_class = None
        trigger_llm = False

        with self._state_lock:
            self.latest_detections = msg.data

            if self.translator.orbiting and self.search_target:
                target_class = self.search_target
                if target_class in new_classes:
                    target_present = True
                    self._search_target_streak += 1
                    if self._search_target_streak >= self.detection_confirm_frames:
                        target_confirmed = True
                        self._search_target_streak = 0
                else:
                    self._search_target_streak = 0
            else:
                self._search_target_streak = 0

            if new_classes != self.last_detection_classes:
                self.last_detection_classes = new_classes
                # Never replan on the search target itself; wait for the
                # consecutive-frame confirmation above.
                if (
                    not target_present
                    and self.auto_replan_on_detection
                    and self.current_command
                    and new_classes
                ):
                    trigger_llm = True

        if target_confirmed and target_class:
            self.get_logger().info(
                f'"{target_class}" confirmed in '
                f'{self.detection_confirm_frames} consecutive frames — '
                'transitioning to target'
            )
            self._target_found(detections, target_class)
            return

        if target_present:
            # Still accumulating confirmation frames; do not change state yet.
            return

        if trigger_llm:
            self.get_logger().info(f'Detection change: {new_classes} — triggering LLM')
            self._call_llm()

    def _target_found(self, detections: list, target_class: str):
        """Stop orbiting and descend toward a detected target object.

        Uses the YOLO bbox_center x-coordinate and the drone's current yaw
        to estimate the bearing toward the target, then flies a short distance
        in that direction and descends to 40% of current altitude (min 5 m).

        Args:
            detections: Parsed list of YOLO detection dicts.
            target_class: YOLO class name that was found (e.g. "person", "car").
        """
        with self._state_lock:
            self.translator.orbiting = False
            self.translator.square_active = False
            self.search_target = None  # search complete — clear the target
            self._search_target_streak = 0
            # Target acquisition supersedes the remaining search mission.
            mission_cleared = not self.mission.is_empty()
            self.mission.clear()

            # Current position from odometry or fall back to last known target
            if self.odometry:
                cur_x = float(self.odometry.position[0])
                cur_y = float(self.odometry.position[1])
                current_alt = abs(float(self.odometry.position[2]))
            else:
                cur_x = self.translator.target_x
                cur_y = self.translator.target_y
                current_alt = abs(self.translator.target_z)

            # Descend to 40% of current altitude, never below 5 m
            hover_alt_z = -max(5.0, current_alt * 0.4)
            target_x = cur_x
            target_y = cur_y
            target_yaw = float('nan')

            target_obj = next(
                (d for d in detections if d.get('class') == target_class), None
            )
            if target_obj and self.odometry:
                # bbox_center[0]: 0 = left edge, 0.5 = centre, 1 = right edge
                bbox_cx = max(0.1, min(0.9, target_obj['bbox_center'][0]))

                # Extract yaw from VehicleOdometry quaternion [w, x, y, z]
                q = self.odometry.q
                yaw = math.atan2(
                    2.0 * (float(q[0]) * float(q[3]) + float(q[1]) * float(q[2])),
                    1.0 - 2.0 * (float(q[2]) ** 2 + float(q[3]) ** 2),
                )

                # Horizontal FOV ~90 deg; offset bearing left/right by pixel position
                bearing_offset = (bbox_cx - 0.5) * math.radians(90)
                target_yaw = yaw + bearing_offset

                # Fly a short distance toward the estimated target position
                move_dist = min(current_alt * 0.3, 8.0)
                target_x = cur_x + move_dist * math.cos(target_yaw)
                target_y = cur_y + move_dist * math.sin(target_yaw)

            self.translator.target_x = target_x
            self.translator.target_y = target_y
            self.translator.target_z = hover_alt_z
            self.translator.target_yaw = target_yaw

        if mission_cleared:
            self._publish_status('mission_cleared', reason='target_found')
        self.get_logger().info(
            f'TARGET FOUND: "{target_class}"! Orbit stopped. '
            f'Descending to {abs(hover_alt_z):.1f} m AGL, '
            f'moving to NED=({target_x:.1f}, {target_y:.1f})'
        )

    def _user_cmd_cb(self, msg: String):
        command = msg.data.strip()

        # Special commands handled locally — no LLM call needed
        if command.lower() in ('reset', 'reset memory', 'clear memory', 'new mission'):
            reset_now = False
            mission_cleared = False
            with self._state_lock:
                mission_cleared = not self.mission.is_empty()
                self.mission.clear()
                self.search_target = None
                self._search_target_streak = 0
                self.current_command = ''
                # A reset supersedes any queued replan.
                self._llm_pending = False
                if self._llm_busy:
                    # LLMClient.history may be in use by the worker; reset it
                    # from the worker's finally block instead of racing it.
                    self._reset_memory_pending = True
                else:
                    reset_now = True

            if mission_cleared:
                self._publish_status('mission_cleared', reason='reset')
            if reset_now:
                self.llm.reset_memory()
                self.get_logger().info(
                    'Memory and search target cleared. Ready for new mission.'
                )
            else:
                self.get_logger().info(
                    'Search target cleared; LLM memory reset will follow the '
                    'in-flight call.'
                )
            return

        with self._state_lock:
            mission_cleared = not self.mission.is_empty()
            self.mission.clear()
            self.current_command = command
        if mission_cleared:
            self._publish_status('mission_cleared', reason='new_command')
        self.get_logger().info(f'New user command: "{command}"')
        # Immediately call LLM on new user command (the request runs in a worker)
        self._call_llm()

    # ─── Core loops ────────────────────────────────────────────────────

    def _offboard_loop(self):
        """10Hz loop: publish offboard heartbeat + trajectory setpoint."""
        # Only the cheap state snapshot is serialized with the LLM worker.
        # Publishing and timestamping stay outside the lock so this loop never
        # waits on network I/O or logging.
        with self._state_lock:
            offboard_msg = self.translator.get_offboard_control_mode()
            setpoint_msg = self.translator.get_setpoint_tick(self.offboard_period)

        # Use the ROS2 clock (synced to PX4 via uXRCE-DDS) for timestamps.
        # time.time() gives Unix epoch μs (~1.7×10^15) but PX4 expects μs
        # since boot (~10^6–10^9), so the messages would be silently dropped.
        ts = int(self.get_clock().now().nanoseconds / 1000)

        offboard_msg.timestamp = ts
        self.offboard_pub.publish(offboard_msg)

        setpoint_msg.timestamp = ts
        self.setpoint_pub.publish(setpoint_msg)

    def _llm_decision_tick(self):
        """Periodic LLM re-evaluation — disabled, LLM called on demand only.

        The LLM is called on new user commands or YOLO detection changes.
        """
        # if not self.current_command:
        #     return
        # self._call_llm()
        pass

    def _mission_tick(self):
        """Advance the mission queue when the active step completes.

        Runs on its own timer, not the 10 Hz offboard loop, so queue checks and
        per-step logging never delay the PX4 heartbeat.
        """
        now = time.monotonic()
        completed_action = None
        next_step = None
        step_number = 0
        total = 0
        advanced = False

        with self._state_lock:
            active = self.mission.active_step
            if active is None:
                return
            completed_action = active.get('action')
            step_number = self.mission.completed_steps + 1
            total = self.mission.total_steps

            pos = None
            if self.odometry:
                p = self.odometry.position
                pos = (float(p[0]), float(p[1]), float(p[2]))

            elapsed = now - self._mission_step_started
            if self.mission.check_completion(pos, self.translator, elapsed):
                advanced = True
                next_step = self.mission.active_step
                self._mission_step_started = now

        if not advanced:
            return

        self._publish_status(
            'step_completed',
            step=step_number,
            total=total,
            action=completed_action,
        )
        if next_step is None:
            self.get_logger().info('Mission complete.')
            self._publish_status('mission_complete', total=total)
            return

        next_action = next_step.get('action')
        self.get_logger().info(
            f'Mission step {step_number + 1}/{total}: {next_action}'
        )
        self._publish_status(
            'step_started',
            step=step_number + 1,
            total=total,
            action=next_action,
        )
        self._apply_llm_command(next_step, from_queue=True)

    def _publish_status(self, state: str, **fields):
        """Publish a JSON mission state transition on /drone/status."""
        payload = {'state': state}
        payload.update(fields)
        self.status_pub.publish(String(data=json.dumps(payload)))

    def _start_mission(self, steps: list) -> bool:
        """Load an LLM mission envelope and apply its first step.

        Returns False without changing state when a newer request or reset has
        already superseded the response.
        """
        with self._state_lock:
            if self._llm_pending or self._reset_memory_pending:
                return False
            self.mission.load(steps)
            first = self.mission.advance()
            self._mission_step_started = time.monotonic()
            total = self.mission.total_steps

        self.get_logger().info(f'Mission accepted: {total} step(s)')
        self._publish_status('mission_started', total=total)
        if first is None:
            self._publish_status('mission_complete', total=0)
            return True

        self._publish_status(
            'step_started',
            step=1,
            total=total,
            action=first.get('action'),
        )
        return self._apply_llm_command(first, from_queue=True)

    def _call_llm(self):
        """Start an LLM request in a daemon worker thread.

        The rate limit and busy guard are cheap; the HTTP request itself is
        performed by ``_llm_worker`` so subscriber callbacks never block the
        single-threaded executor or the 10 Hz offboard loop.
        """
        with self._state_lock:
            if self._llm_busy:
                # A newer mission or detection arrived while the worker was
                # busy. Re-run once the in-flight request finishes.
                self._llm_pending = True
                return
            now = time.time()
            # Rate limit: don't call more than once per 3 seconds
            if now - self.last_llm_call < 3.0:
                return
            self.last_llm_call = now
            self._llm_busy = True

        try:
            threading.Thread(
                target=self._llm_worker,
                name='brain-llm-worker',
                daemon=True,
            ).start()
        except Exception as e:
            with self._state_lock:
                self._llm_busy = False
            self.get_logger().error(f'Failed to start LLM worker: {e}')

    def _llm_worker(self):
        """Run the blocking LLM request and apply its command off-executor."""
        try:
            # Snapshot the prompt state atomically; the request itself runs
            # without the translator lock so the offboard timer stays live.
            with self._state_lock:
                drone_state = self._format_drone_state()
                user_command = self.current_command
                yolo_detections = self.latest_detections

            self.get_logger().info('=' * 60)
            self.get_logger().info('>>> LLM INPUT <<<')
            self.get_logger().info(f'User command: {user_command}')
            self.get_logger().info(f'Drone state:\n{drone_state}')
            self.get_logger().info(f'YOLO detections: {yolo_detections}')
            self.get_logger().info('Calling the configured LLM provider...')

            cmd = self.llm.ask(drone_state, user_command, yolo_detections)
            self.get_logger().info('>>> LLM OUTPUT <<<')

            thought = cmd.pop('thought', None)
            if thought:
                self.get_logger().info(f'LLM reasoning: {thought}')
            steps = cmd.pop('steps', None)

            # Do not apply a response that a newer request or a reset has
            # already superseded. The finally block starts the newer request.
            if steps is not None:
                self.get_logger().info(f'LLM mission: {len(steps)} step(s)')
                applied = self._start_mission(steps)
            else:
                self.get_logger().info(f'LLM action: {cmd}')
                applied = self._apply_llm_command(cmd)

            if not applied:
                self.get_logger().info(
                    'Discarding stale LLM result; a newer request or reset is pending'
                )

        except Exception as e:
            self.get_logger().error(f'LLM call failed: {e}')
        finally:
            # Keep _llm_busy set while applying a deferred reset so no new
            # worker can race with LLMClient.history.
            with self._state_lock:
                reset_memory = self._reset_memory_pending
                self._reset_memory_pending = False

            if reset_memory:
                self.llm.reset_memory()
                self.get_logger().info('Deferred LLM memory reset applied.')

            with self._state_lock:
                # A reset requested during the reset above is already
                # satisfied; clear it before releasing the busy guard.
                self._reset_memory_pending = False
                self._llm_busy = False
                rerun = self._llm_pending
                self._llm_pending = False

            if rerun:
                # Process the newest command/detection state in a fresh worker.
                # This still honors the normal 3-second rate limit.
                self._call_llm()

    def _apply_llm_command(self, cmd: dict, from_queue: bool = False) -> bool:
        """Apply a parsed LLM action with only brief translator locking.

        Args:
            cmd: Sanitized-before-use action dict from the LLM or mission queue.
            from_queue: True when this action came from the MissionQueue. A
                direct LLM response supersedes any remaining queued steps;
                queued hold/land/rtl actions also clear the rest of the queue.

        Returns False without changing state if a newer request or a reset
        arrived while the LLM response was in flight.
        """
        safe_cmd, warnings = self.safety.validate(cmd)
        action = safe_cmd.get('action')
        hold_stopped_pattern = False

        with self._state_lock:
            if self._llm_pending or self._reset_memory_pending:
                return False

            mission_cleared = False
            if not from_queue or action in ('hold', 'land', 'rtl'):
                mission_cleared = not self.mission.is_empty()
                self.mission.clear()

            # Orbit with a search goal: extract the YOLO class to watch for
            if action == 'orbit':
                self.search_target = safe_cmd.get('target_class', None)
                self._search_target_streak = 0

            # Hold while orbiting/square: stop the pattern and freeze at current position
            elif action == 'hold' and (
                self.translator.orbiting or self.translator.square_active
            ):
                self.translator.orbiting = False
                self.translator.square_active = False
                self.search_target = None
                self._search_target_streak = 0
                hold_stopped_pattern = True
                if self.odometry:
                    pos = self.odometry.position
                    self.translator.target_x = float(pos[0])
                    self.translator.target_y = float(pos[1])
                    self.translator.target_z = float(pos[2])

            extra_msgs = self.translator.process_command(safe_cmd)

            # Any command that leaves orbit mode also ends the search goal.
            if not self.translator.orbiting and self.search_target:
                self.search_target = None
                self._search_target_streak = 0

            search_target = self.search_target
            target_x = self.translator.target_x
            target_y = self.translator.target_y
            target_z = self.translator.target_z
            orbiting = self.translator.orbiting
            square_active = self.translator.square_active

        if mission_cleared:
            reason = (
                action if action in ('hold', 'land', 'rtl')
                else 'new_llm_command'
            )
            self._publish_status('mission_cleared', reason=reason)

        for warning in warnings:
            self.get_logger().warn(f'Safety guard: {warning}')

        if action == 'orbit':
            if search_target:
                self.get_logger().info(
                    f'Search orbit: will stop when YOLO detects "{search_target}"'
                )
            else:
                self.get_logger().info('Pure loiter orbit (no search target)')
        elif hold_stopped_pattern:
            self.get_logger().info('Hold: pattern stopped, holding current position')

        self.get_logger().info('>>> COMMAND TRANSLATOR <<<')
        self.get_logger().info(
            f'Action: {action} | '
            f'Target NED: x={target_x:.1f}, '
            f'y={target_y:.1f}, '
            f'z={target_z:.1f} | '
            f'Orbiting: {orbiting} | '
            f'Square: {square_active} | '
            f'Extra PX4 msgs: {len(extra_msgs)}'
        )
        self.get_logger().info('=' * 60)

        ts = int(self.get_clock().now().nanoseconds / 1000)
        for _, msg in extra_msgs:
            msg.timestamp = ts
            self.command_pub.publish(msg)

        return True

    def _format_drone_state(self) -> str:
        """Format current telemetry into a human-readable string for the LLM."""
        lines = []

        if self.gps:
            lines.append(
                f'GPS: lat={self.gps.latitude_deg:.6f}, '
                f'lon={self.gps.longitude_deg:.6f}, '
                f'alt={self.gps.altitude_msl_m:.1f}m MSL, '
                f'fix={self.gps.fix_type}'
            )
        else:
            lines.append('GPS: No fix')

        if self.odometry:
            pos = self.odometry.position
            vel = self.odometry.velocity
            lines.append(
                f'Local position (NED): x={pos[0]:.1f}m, y={pos[1]:.1f}m, z={pos[2]:.1f}m'
            )
            lines.append(
                f'Velocity (NED): vx={vel[0]:.1f}, vy={vel[1]:.1f}, vz={vel[2]:.1f} m/s'
            )
        else:
            lines.append('Odometry: Not available')

        if self.battery:
            lines.append(
                f'Battery: {self.battery.remaining * 100:.0f}% '
                f'({self.battery.voltage_v:.1f}V)'
            )

        if self.vehicle_status:
            lines.append(f'Armed: {self.armed} (from vehicle_status arming_state={self.vehicle_status.arming_state})')
            lines.append(f'Nav state: {self.vehicle_status.nav_state}')
        else:
            lines.append(f'Armed: {self.armed} (vehicle_status not received — inferred from altitude)')

        if self.translator.home_set:
            lines.append(
                f'Home GPS (NED origin): lat={self.translator.home_lat:.6f}, '
                f'lon={self.translator.home_lon:.6f}, '
                f'alt={self.translator.home_alt:.1f}m MSL'
            )
        else:
            lines.append('Home GPS: not set yet')

        lines.append(f'Orbiting: {self.translator.orbiting}')
        if self.search_target:
            lines.append(f'Search mode: actively scanning for "{self.search_target}"')
        lines.append(
            f'Current target (NED): '
            f'x={self.translator.target_x:.1f}, '
            f'y={self.translator.target_y:.1f}, '
            f'z={self.translator.target_z:.1f}'
        )

        active_step = self.mission.active_step
        if active_step is not None:
            lines.append(
                f'Mission: step {self.mission.completed_steps + 1}/'
                f'{self.mission.total_steps} active '
                f'({active_step.get("action")}), '
                f'{self.mission.pending_count} pending'
            )
        else:
            lines.append('Mission: idle')

        return '\n'.join(lines)


def main(args=None):
    rclpy.init(args=args)
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
