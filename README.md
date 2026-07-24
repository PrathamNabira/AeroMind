# AeroMind

**Natural-language mission control for PX4 drones.**

AeroMind is an autonomous PX4 drone control system that translates natural-language operator instructions into deterministic, multi-step flight missions using Large Language Models (Ollama or OpenAI-compatible APIs) and real-time YOLOv8 perception. A built-in `SafetyGuard` and sequential `MissionQueue` sit between the LLM and the flight controller so the vehicle only ever receives checked, translated commands.

---

## Key Features

- **Non-blocking async LLM decision loop** — Runs LLM inference in a dedicated worker thread off the ROS2 executor so PX4's safety-critical `10 Hz` OFFBOARD heartbeat (`OffboardControlMode` + `TrajectorySetpoint`) is never delayed or interrupted.
- **Deterministic `SafetyGuard`** — Intercepts every LLM command and queued mission step before execution to enforce NED altitude bounds (`5–120 m`), horizontal speed clamping (`0.5–10 m/s`), origin-centered geofence limits (`250 m` radius, rejecting violations to `hold`), and latched low-battery auto-RTL (`< 20%`).
- **Multi-provider `LLMClient` with validation & retry** — Supports local Ollama servers (`/api/chat`) and OpenAI-compatible endpoints (`/chat/completions` such as OpenAI, DeepSeek, or OpenRouter), stripping Markdown fences, validating schemas, retrying invalid JSON once with the error message, and falling back safely to `hold`.
- **Sequential `MissionQueue`** — Executes compound natural-language missions (`{"thought": "...", "steps": [...]}`) step-by-step using 3D arrival radius, square-survey completion, timed orbit duration, or consecutive-frame YOLO target confirmation.
- **Full ROS2 Jazzy + PX4 SITL + Gazebo + YOLOv8 pipeline** — Bridges Gazebo Harmonic camera frames (`ros_gz_bridge`), runs Ultralytics YOLOv8 object detection (`yolo_detector`), and streams PX4 uORB commands over uXRCE-DDS (`brain_node`).

---

## Architecture & Project Structure

### Data Flow

```mermaid
flowchart TD
    OP["Operator"] -->|Natural-language mission| INPUT["brain_node"]
    INPUT --> LLM["LLMClient (Ollama / OpenAI-compatible)"]
    YOLO["YOLOv8 (/yolo/detections)"] --> LLM
    YOLO -->|Target lock confirmation| EXEC
    LLM -->|Single action or steps envelope| GUARD["SafetyGuard (Altitude, Speed, Geofence)"]
    GUARD -->|Sanitized commands| QUEUE["MissionQueue (Sequential Step Execution)"]
    QUEUE --> EXEC["Flight Execution (10 Hz OFFBOARD)"]
    EXEC -->|CommandTranslator| PX4["uXRCE-DDS -> PX4 SITL / Gazebo"]
    PX4 -->|/fmu/out/* telemetry| INPUT
```

### Repository Layout

```text
.
├── README.md                                  # Project documentation
├── setup_workspace.sh                         # Ubuntu 24.04 / ROS2 Jazzy / px4_msgs setup script
├── worlds/
│   └── aeromind_demo.sdf                      # Gazebo Harmonic world (walking person + car)
├── tests/
│   ├── conftest.py                            # ROS-free px4_msgs stub & test path setup
│   ├── test_llm_and_queue.py                  # LLMClient & MissionQueue unit tests
│   └── test_safety_and_translator.py          # SafetyGuard & CommandTranslator unit tests
└── src/
    └── aeromind/
        ├── package.xml                        # ament_python ROS2 manifest
        ├── setup.py                           # ROS2 console scripts & launch/config install rules
        ├── setup.cfg
        ├── resource/aeromind
        ├── config/
        │   ├── params.yaml.template           # Committed parameter template
        │   └── params.yaml                    # Local parameters (gitignored)
        ├── launch/
        │   └── aeromind.launch.py             # Launches ros_gz_bridge, yolo_detector, brain_node
        └── aeromind/
            ├── __init__.py
            ├── brain_node.py                  # ROS2 orchestrator & 10 Hz OFFBOARD publisher
            ├── command_translator.py          # Sanitized JSON actions -> PX4 messages
            ├── llm_client.py                  # Ollama / OpenAI-compatible client & validator
            ├── mission_queue.py               # Ordered multi-step mission state machine
            ├── safety_guard.py                # Deterministic altitude, speed & geofence checks
            └── yolo_detector.py               # ROS2 YOLOv8 camera detector node
```

---

## Quickstart — Full PX4 SITL + Gazebo + ROS2 Jazzy

### Prerequisites

- **Ubuntu 24.04** with **ROS2 Jazzy**
- **PX4-Autopilot** built for Gazebo Harmonic (`make px4_sitl gz_x500_mono_cam`)
- **Micro XRCE-DDS Agent** (`MicroXRCEAgent udp4 -p 8888`)
- **Ollama** or an **OpenAI-compatible** LLM endpoint

### 1. Install workspace dependencies & build

```bash
bash setup_workspace.sh
```

Copy the parameter template into `src/aeromind/config/params.yaml` (gitignored) and configure your LLM provider before building:

```bash
cp src/aeromind/config/params.yaml.template src/aeromind/config/params.yaml
# Edit src/aeromind/config/params.yaml (llm_provider, llm_base_url, llm_model, safety_*, etc.)
```

Optionally symlink `worlds/aeromind_demo.sdf` into PX4's Gazebo worlds folder to spawn the demo `person` and `car`:

```bash
ln -s "$PWD/worlds/aeromind_demo.sdf" ~/PX4-Autopilot/Tools/simulation/gz/worlds/aeromind_demo.sdf
```

Rebuild the package so `params.yaml` is installed into the ROS2 share directory:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select aeromind
source install/setup.bash
```

### 2. Launch the full stack (4 terminals)

```bash
# Terminal 1 — PX4 SITL + Gazebo Harmonic
cd ~/PX4-Autopilot
PX4_GZ_WORLD=aeromind_demo make px4_sitl gz_x500_mono_cam

# Terminal 2 — uXRCE-DDS bridge
MicroXRCEAgent udp4 -p 8888

# Terminal 3 — LLM server (if using local Ollama)
ollama serve
# (Or export OPENAI_API_KEY=... if params.yaml uses llm_provider: "openai_compatible")

# Terminal 4 — AeroMind (ros_gz_bridge + yolo_detector + brain_node)
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch aeromind aeromind.launch.py
```

### 3. Send commands & monitor status

```bash
ros2 topic pub /user_command std_msgs/msg/String \
  "data: 'Take off to 20m and search for a person'" --once

ros2 topic echo /drone/status
```

---

## Supported Mission Commands & Example Prompts

The LLM outputs either a single JSON action or a multi-step mission envelope (`{"thought": "...", "steps": [...]}`):

```json
{
  "thought": "Vehicle is disarmed. Arm and climb to 20 m, fly 30 m north, then survey a 30 m box.",
  "steps": [
    {"action": "arm_offboard", "alt_z": -20.0},
    {"action": "position_ned", "x": 30.0, "y": 0.0, "z": -20.0},
    {"action": "square_survey", "side": 30.0, "alt_z": -20.0, "speed": 4.0, "loops": 1}
  ]
}
```

### Supported JSON Actions

| Action | Key Parameters | Behavior |
|---|---|---|
| `arm_offboard` | `alt_z` *(optional, negative NED m)* | Arms the vehicle, enters PX4 `OFFBOARD` mode, and optionally climbs to `alt_z`. |
| `position_ned` | `x`, `y`, `z`, `yaw_rad` *(optional)* | Flies to an absolute NED coordinate (`x` North, `y` East, `z` Down). |
| `orbit` | `cx`, `cy`, `alt_z`, `radius`, `speed`, `duration_sec`, `target_class` | Orbits a NED center; exits on `duration_sec` or when `target_class` is confirmed by YOLO. |
| `square_survey` | `side`, `alt_z`, `speed`, `loops` | Flies a square pattern around the current target for `loops` laps, then holds. |
| `set_heading` | `heading_deg` *(0 = North, 90 = East)* | Rotates yaw to the requested compass bearing. |
| `set_speed` | `speed` *(m/s)* | Updates cruise/orbit groundspeed (`MAV_CMD_DO_CHANGE_SPEED`). |
| `look_at_gps` | `lat`, `lon`, `alt` | Points camera ROI at a GPS coordinate (`MAV_CMD_DO_SET_ROI_LOCATION`). |
| `hold` | — | Stops active orbit/square patterns, clears queued steps, and holds position. |
| `land` | — | Descends vertically and lands at the current position (`MAV_CMD_NAV_LAND`). |
| `rtl` | — | Clears queued steps, returns to home `(0, 0)`, and lands (`MAV_CMD_NAV_RETURN_TO_LAUNCH`). |

### Example Multi-Step Prompts

- `"Take off to 20m then fly 40m north then run a 30m square survey"`
- `"Take off to 20m and search for a person"`
- `"Go 30m north and 20m east at 25m altitude then face east then RTL"`
- `"Fly to x=400 y=0 at 20m"` *(demonstrates `SafetyGuard` geofence rejection and fallback to `hold`)*

---

## Running Tests

The core modules are pure Python and run without ROS2, PX4, Gazebo, YOLO weights, or network access (`tests/conftest.py` provides a lightweight `px4_msgs` stub):

```bash
pytest -v
```

The tests cover the LLM client, mission queue, safety guard, and command translator.

---

## Configuration (`config/params.yaml`)

Runtime ROS2 parameters live in `src/aeromind/config/params.yaml` (copied from `src/aeromind/config/params.yaml.template`):

| Node | Parameter | Default | Description |
|---|---|---|---|
| `brain_node` | `offboard_rate_hz` | `10.0` | `OFFBOARD` heartbeat & trajectory setpoint publish rate |
| `brain_node` | `llm_provider` | `"ollama"` | `"ollama"` or `"openai_compatible"` |
| `brain_node` | `llm_base_url` | `"http://localhost:11434"` | Provider root URL (no `/chat/completions` suffix) |
| `brain_node` | `llm_model` | `"qwen2.5:7b"` | Model identifier sent to the provider |
| `brain_node` | `llm_api_key_env` | `"OPENAI_API_KEY"` | Environment variable storing the bearer token for `openai_compatible` |
| `brain_node` | `llm_timeout_sec` | `30.0` | HTTP request timeout for LLM calls |
| `brain_node` | `safety_min_alt_m` / `safety_max_alt_m` | `5.0` / `120.0` | Allowed AGL altitude range enforced by `SafetyGuard` |
| `brain_node` | `safety_max_speed_mps` | `10.0` | Maximum horizontal speed clamp (`0.5–10.0 m/s`) |
| `brain_node` | `safety_max_geofence_radius_m` | `250.0` | Maximum distance from NED origin `(0, 0)` before rejecting to `hold` |
| `brain_node` | `low_battery_rtl_pct` | `0.20` | Battery fraction threshold that triggers one latched auto-RTL |
| `brain_node` | `detection_confirm_frames` | `3` | Consecutive YOLO frames required before target acquisition during search |
| `brain_node` | `mission_arrival_radius_m` | `1.5` | 3D arrival radius for `arm_offboard` and `position_ned` queue steps |
| `brain_node` | `mission_orbit_duration_sec` | `60.0` | Default timed-orbit duration when `duration_sec` and `target_class` are omitted |
| `yolo_detector` | `model_path` | `"yolov8n.pt"` | Ultralytics YOLOv8 weights path |
| `yolo_detector` | `confidence_threshold` | `0.5` | Minimum detection confidence |
| `yolo_detector` | `camera_topic` | `"/camera"` | ROS2 image topic bridged from Gazebo |
| `yolo_detector` | `skip_frames` | `2` | Run inference every `skip_frames + 1` frames (`2` = every 3rd frame) |

---

## License

MIT
