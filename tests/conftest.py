"""Pytest bootstrap: make the package importable and stub PX4 messages.

The tests only exercise pure-Python modules, so a minimal ``px4_msgs`` stub is
installed before test collection. This keeps the suite runnable without ROS2,
PX4, or a sourced workspace.
"""

import sys
import types
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "aeromind"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


class _OffboardControlMode:
    def __init__(self):
        self.timestamp = 0
        self.position = False
        self.velocity = False
        self.acceleration = False
        self.attitude = False
        self.body_rate = False


class _TrajectorySetpoint:
    def __init__(self):
        self.timestamp = 0
        self.position = [float("nan")] * 3
        self.yaw = float("nan")


class _VehicleCommand:
    def __init__(self):
        self.timestamp = 0
        self.command = 0
        for i in range(1, 8):
            setattr(self, f"param{i}", 0.0)
        self.target_system = 0
        self.target_component = 0
        self.source_system = 0
        self.source_component = 0
        self.from_external = False


def _install_px4_stub():
    """Install a minimal fake ``px4_msgs.msg`` package.

    Always override, so the suite is deterministic even if a real (ROS-bound)
    ``px4_msgs`` happens to be importable in the current environment.
    """
    package = types.ModuleType("px4_msgs")
    messages = types.ModuleType("px4_msgs.msg")
    messages.OffboardControlMode = _OffboardControlMode
    messages.TrajectorySetpoint = _TrajectorySetpoint
    messages.VehicleCommand = _VehicleCommand
    package.msg = messages
    sys.modules["px4_msgs"] = package
    sys.modules["px4_msgs.msg"] = messages


_install_px4_stub()
