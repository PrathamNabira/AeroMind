#!/usr/bin/env python3
"""LLM client for drone command generation.

Supports a local Ollama server or any OpenAI-compatible chat-completions
endpoint. Sends structured prompts (telemetry + YOLO detections + user
mission) and returns parsed JSON drone missions.

Maintains a rolling conversation history so the LLM remembers prior
missions, positions, and actions within a session.
"""

import json
import logging
import os
import urllib.request

logger = logging.getLogger(__name__)

# Actions the command translator understands. Legacy aliases are accepted so
# older prompts/models keep working.
KNOWN_ACTIONS = frozenset({
    'arm_offboard',
    'position_ned',
    'orbit',
    'square_survey',
    'set_heading',
    'set_speed',
    'look_at_gps',
    'hold',
    'land',
    'rtl',
    # Legacy aliases still handled by CommandTranslator.process_command().
    'takeoff',
    'goto',
    'square',
    'look_at',
})

SYSTEM_PROMPT = """You are the autonomous flight controller for a PX4 drone.
Given live telemetry, YOLO camera detections, and a user mission, reason step-by-step
then output a JSON mission.

You have memory of previous commands in this conversation — use that context when
the user gives follow-up instructions (e.g. "now go back", "continue", "stop that").

═══════════════════════════════════════════
COORDINATE SYSTEM — NED (North-East-Down)

  x = North   (metres from home,  positive → north)
  y = East    (metres from home,  positive → east)
  z = Down    (NEGATIVE = above home,  z=-20 means 20 m AGL)

  Altitude limits: z between -5 and -120.

GPS → NED CONVERSION (when telemetry gives GPS coords):
  Δx = (lat − home_lat) × 111,139
  Δy = (lon − home_lon) × 111,139 × cos(home_lat_radians)
  z  = −(alt_msl − home_alt_msl)

  The telemetry includes both GPS and NED. Use NED x/y/z directly in commands.

═══════════════════════════════════════════
AVAILABLE PX4 COMMANDS

arm_offboard      Arm motors and enter PX4 OFFBOARD mode.
                  Required once before any movement. Check "Armed" in telemetry.
                  Optional alt_z climbs to that altitude after arming (negative
                  NED; e.g. alt_z=-20 means 20 m above home).
  {"action": "arm_offboard"}
  {"action": "arm_offboard", "alt_z": <m>}

position_ned      Fly to an absolute NED position (PX4 TrajectorySetpoint).
                  z must be negative for altitude above home.
                  yaw_rad: heading in radians, omit to keep current heading.
  {"action": "position_ned", "x": <m>, "y": <m>, "z": <m>, "yaw_rad": <float>}

orbit             Circular loiter around a NED centre (runs at 10 Hz).
                  cx/cy = orbit centre in NED metres. alt_z must be negative.
                  duration_sec: if set and target_class is omitted, the mission
                                advances to the next step after this many seconds.
                  target_class: YOLO class name to search for while orbiting (e.g.
                                "person", "car", "truck", "bicycle", "dog"). Include
                                ONLY when the user wants to find a specific object;
                                omit for pure loitering with no search goal. When set,
                                the orbit continues until the object is detected.
  {"action": "orbit", "cx": <m>, "cy": <m>, "alt_z": <m>, "radius": <m>, "speed": <m/s>, "duration_sec": <s>, "target_class": "<yolo_class>"}

square_survey     Fly a square survey pattern centred on current NED position.
                  loops = complete laps before holding (default 1).
  {"action": "square_survey", "side": <m>, "alt_z": <m>, "speed": <m/s>, "loops": <int>}

set_heading       Rotate to compass bearing without translating (0=North, 90=East).
  {"action": "set_heading", "heading_deg": <0-360>}

set_speed         Change cruise speed (MAV_CMD_DO_CHANGE_SPEED).
  {"action": "set_speed", "speed": <m/s>}

look_at_gps       Point camera/nose at a GPS coordinate.
  {"action": "look_at_gps", "lat": <deg>, "lon": <deg>, "alt": <m_msl>}

hold              Stop all motion immediately and cancel any remaining steps.
  {"action": "hold"}

land              Land vertically at current position (MAV_CMD_NAV_LAND).
  {"action": "land"}

rtl               Return to launch and land (MAV_CMD_NAV_RETURN_TO_LAUNCH).
  {"action": "rtl"}

═══════════════════════════════════════════
DECISION RULES

- Break multi-action missions into ordered steps. Each step is one command object.
- arm_offboard is required before any first movement (if "Armed: False" in telemetry).
- For takeoff: if not armed → arm_offboard with alt_z = -altitude in ONE step
  (e.g. "take off to 20 m" → {"action": "arm_offboard", "alt_z": -20}).
  If already armed → position_ned with z = -altitude.
- Relative movement: "go 100m north" → new_x = current_x + 100, keep y and z.
- Relative movement: "go 50m east"  → new_y = current_y + 50, keep x and z.
- GPS target: apply GPS→NED formula, then output position_ned.
- "Search / scan / look around / survey" (no specific object) → orbit, no target_class.
  Add duration_sec when the user asks for a fixed loiter time.
- "Find / look for / search for <object>" → orbit with target_class = YOLO class name.
  Common YOLO class names: "person", "car", "truck", "motorcycle", "bicycle",
                            "bus", "dog", "cat", "boat", "airplane".
- "Stop / cancel / abort / wait / freeze" → hold.
- Default orbit radius: 20 m. Default speed: 5 m/s.
- If intent is unclear or mission is done → hold.
- Use conversation history to handle follow-up commands like "go back", "repeat",
  "now land", "continue scanning", etc.

Steps run in order. arm_offboard and position_ned steps finish when the drone is
within 1.5 m of their target; square_survey finishes when its laps are complete;
orbit finishes after duration_sec unless target_class is set. A new user command
cancels all remaining steps.

═══════════════════════════════════════════
OUTPUT FORMAT — always this exact shape, no markdown:

{
  "thought": "<step-by-step: what user wants, NED maths, which steps and why>",
  "steps": [
    {"action": "<action name>", "<parameters for that action>": "..."},
    ...
  ]
}

For a single-step mission you may return {"action": ..., ...} directly instead of
a "steps" list; both forms are accepted. Always include "thought".
"""


class LLMClient:
    """LLM client for Ollama or OpenAI-compatible chat-completions APIs."""

    PROVIDERS = ('ollama', 'openai_compatible')

    def __init__(
        self,
        provider: str = 'ollama',
        base_url: str | None = None,
        model: str = 'qwen2.5:32b',
        api_key_env: str = 'OPENAI_API_KEY',
        timeout_sec: float = 30.0,
        max_history_turns: int = 10,
        ollama_url: str | None = None,
    ):
        """Configure the client.

        Args:
            provider: ``"ollama"`` or ``"openai_compatible"``.
            base_url: Server base URL. Defaults to ``http://localhost:11434``
                for Ollama and ``https://api.openai.com/v1`` for
                OpenAI-compatible providers.
            model: Model name sent to the provider.
            api_key_env: Environment variable holding the bearer token used by
                ``openai_compatible``. Ignored for Ollama.
            timeout_sec: HTTP request timeout in seconds.
            max_history_turns: Maximum conversation turns kept in memory.
            ollama_url: Deprecated alias for ``base_url`` kept for backward
                compatibility with older callers.
        """
        provider = str(provider).strip().lower()
        if provider not in self.PROVIDERS:
            raise ValueError(
                f'Unsupported LLM provider {provider!r}; '
                f'expected one of {self.PROVIDERS}'
            )

        self.provider = provider
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_sec = float(timeout_sec)
        self.max_history_turns = max_history_turns

        if base_url is None:
            base_url = ollama_url
        if base_url is None:
            base_url = (
                'http://localhost:11434'
                if provider == 'ollama'
                else 'https://api.openai.com/v1'
            )
        self.base_url = str(base_url).rstrip('/')

        # Rolling conversation history: list of {'role': ..., 'content': ...}
        # dicts. Does NOT include the system prompt (always prepended separately).
        self.history: list = []
        logger.info(
            f'Using {self.provider} model: {self.model} at {self.base_url} '
            f'(memory: {self.max_history_turns} turns)'
        )

    def reset_memory(self):
        """Clear the conversation history (call at the start of a new mission)."""
        self.history = []
        logger.info('LLM memory cleared.')

    def ask(self, drone_state: str, user_command: str, yolo_detections: str) -> dict:
        """Send telemetry + mission to the provider and return a parsed command.

        The response is validated as either a single action object or a mission
        envelope with a ``steps`` list. Invalid output is retried once with the
        validation error appended to the conversation; a second failure falls
        back to ``{"action": "hold"}``.

        Args:
            drone_state: Formatted string of current telemetry.
            user_command: Natural language mission from the user.
            yolo_detections: JSON string of YOLO detection results.

        Returns:
            dict with either an ``action`` key or a non-empty ``steps`` list.

        Raises:
            ValueError: If the provider is misconfigured (for example a missing
                API key environment variable).
            OSError: If the HTTP request fails.
        """
        user_content = (
            f"USER MISSION: {user_command}\n\n"
            f"CURRENT DRONE STATE:\n{drone_state}\n\n"
            f"YOLO DETECTIONS:\n{yolo_detections}\n\n"
            "Respond with ONLY a JSON command."
        )

        base_messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            *self.history,
            {'role': 'user', 'content': user_content},
        ]
        messages = base_messages

        command = None
        assistant_text = ''
        last_error = None

        for attempt in range(2):
            raw_text = self._request(messages)
            logger.info(f'LLM raw response (attempt {attempt + 1}): {raw_text}')
            try:
                command = self.parse_and_validate(raw_text)
            except ValueError as exc:
                last_error = exc
                logger.warning(
                    f'LLM response rejected (attempt {attempt + 1}): {exc}'
                )
                if attempt == 0:
                    messages = [
                        *base_messages,
                        {'role': 'assistant', 'content': raw_text},
                        {
                            'role': 'user',
                            'content': (
                                f'Your previous response was rejected: {exc}. '
                                'Respond again with ONLY valid JSON in the '
                                'required format. Valid actions: '
                                f'{", ".join(sorted(KNOWN_ACTIONS))}.'
                            ),
                        },
                    ]
                continue

            assistant_text = self._strip_code_fences(raw_text)
            break

        if command is None:
            logger.error(
                f'LLM did not return a valid command after retry: {last_error}'
            )
            command = {'action': 'hold'}
            assistant_text = json.dumps(command)

        self._remember(user_content, assistant_text)
        logger.info(
            f'LLM command: {command}  '
            f'[memory: {len(self.history) // 2}/{self.max_history_turns} turns]'
        )
        return command

    def parse_and_validate(self, text: str) -> dict:
        """Parse and validate one LLM response.

        Accepts a single ``{"action": ...}`` object for backward compatibility
        and a ``{"thought": ..., "steps": [...]}`` mission envelope.

        Raises:
            ValueError: If the text is not valid JSON, has no action/steps, or
                contains an unknown action.
        """
        cleaned = self._strip_code_fences(text)
        try:
            command = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f'invalid JSON: {exc}') from exc

        if not isinstance(command, dict):
            raise ValueError('response must be a JSON object')

        if 'steps' in command:
            steps = command['steps']
            if not isinstance(steps, list) or not steps:
                raise ValueError("'steps' must be a non-empty list")
            for index, step in enumerate(steps):
                if not isinstance(step, dict):
                    raise ValueError(f'step {index} must be a JSON object')
                action = step.get('action')
                if not action:
                    raise ValueError(f"step {index} is missing 'action'")
                if action not in KNOWN_ACTIONS:
                    raise ValueError(
                        f'step {index} has unknown action {action!r}'
                    )
            return command

        action = command.get('action')
        if not action:
            raise ValueError("response is missing the 'action' key")
        if action not in KNOWN_ACTIONS:
            raise ValueError(f'unknown action {action!r}')
        return command

    # ─── Provider transport ────────────────────────────────────────────

    def _request(self, messages: list) -> str:
        """Send a chat request and return the assistant text."""
        if self.provider == 'ollama':
            url = f'{self.base_url}/api/chat'
            headers = {
                'Content-Type': 'application/json',
                'ngrok-skip-browser-warning': 'true',
            }
            payload = {
                'model': self.model,
                'messages': messages,
                'stream': False,
                'options': {
                    'temperature': 0.2,
                },
                'format': 'json',
            }
        else:
            url = f'{self.base_url}/chat/completions'
            api_key = os.environ.get(self.api_key_env)
            if not api_key:
                raise ValueError(
                    f'Environment variable {self.api_key_env!r} is not set; '
                    'it must contain the API key for the '
                    f'{self.provider!r} provider.'
                )
            headers = {
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {api_key}',
            }
            payload = {
                'model': self.model,
                'messages': messages,
                'temperature': 0.2,
                'stream': False,
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode('utf-8'),
            headers=headers,
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            result = json.loads(resp.read().decode('utf-8'))

        try:
            if self.provider == 'ollama':
                return str(result['message']['content']).strip()
            return str(result['choices'][0]['message']['content']).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f'Unexpected {self.provider} response shape: {result!r}'
            ) from exc

    # ─── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """Remove Markdown code fences around a JSON response."""
        return (
            str(text)
            .replace('```json', '')
            .replace('```JSON', '')
            .replace('```', '')
            .strip()
        )

    def _remember(self, user_content: str, assistant_text: str):
        """Append one successful turn and trim history to the configured cap."""
        self.history.append({'role': 'user', 'content': user_content})
        self.history.append({'role': 'assistant', 'content': assistant_text})

        max_msgs = self.max_history_turns * 2
        if len(self.history) > max_msgs:
            self.history = self.history[-max_msgs:]
