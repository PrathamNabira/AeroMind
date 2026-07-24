#!/usr/bin/env python3
"""Pure-Python safety checks for LLM-generated drone commands.

The guard has no ROS2 dependencies, so it can be unit tested on any machine.
It sanitizes a command dict (altitude sign/range, speed range) and rejects
targets outside the configured geofence before they reach the translator.
"""

import math


class SafetyGuard:
    """Clamp or reject unsafe LLM commands before command translation."""

    def __init__(
        self,
        min_alt_m: float = 5.0,
        max_alt_m: float = 120.0,
        max_speed_mps: float = 10.0,
        max_geofence_radius_m: float = 250.0,
    ):
        """Configure the limits applied by :meth:`validate`.

        Args:
            min_alt_m: Minimum altitude above home in metres (positive).
            max_alt_m: Maximum altitude above home in metres (positive).
            max_speed_mps: Maximum horizontal speed in metres per second.
            max_geofence_radius_m: Maximum distance from the NED origin in
                metres. ``position_ned`` and ``orbit`` targets beyond it are
                rejected and replaced with ``hold``.
        """
        self.min_alt_m = float(min_alt_m)
        self.max_alt_m = float(max_alt_m)
        self.max_speed_mps = float(max_speed_mps)
        self.max_geofence_radius_m = float(max_geofence_radius_m)
        self.min_speed_mps = 0.5

    def validate(self, cmd: dict) -> tuple[dict, list[str]]:
        """Return a sanitized copy of ``cmd`` and human-readable warnings.

        The input dict is never mutated. Altitude fields (``z`` and ``alt_z``)
        are converted to negative NED values and clamped to
        ``[-max_alt_m, -min_alt_m]``. ``speed`` is clamped to
        ``[0.5, max_speed_mps]``. A ``position_ned`` or ``orbit`` command whose
        target lies outside ``max_geofence_radius_m`` is replaced with
        ``{"action": "hold"}``.

        Args:
            cmd: Parsed LLM action dict.

        Returns:
            Tuple of ``(sanitized_command, warnings)``.
        """
        safe_cmd = dict(cmd)
        warnings: list[str] = []

        self._sanitize_altitude(safe_cmd, 'z', warnings)
        self._sanitize_altitude(safe_cmd, 'alt_z', warnings)
        self._sanitize_speed(safe_cmd, warnings)
        self._check_geofence(safe_cmd, warnings)

        return safe_cmd, warnings

    def _sanitize_altitude(
        self, cmd: dict, field: str, warnings: list[str]
    ) -> None:
        """Flip positive altitude values to NED and clamp to the altitude range."""
        if field not in cmd:
            return

        value = self._as_float(cmd[field])
        if value is None or not math.isfinite(value):
            return

        if value > 0.0:
            warnings.append(
                f'{field}={value:.1f} m was positive; converted to NED '
                f'{-value:.1f} m'
            )
            value = -value

        clamped = max(-self.max_alt_m, min(-self.min_alt_m, value))
        if clamped != value:
            warnings.append(
                f'{field}={value:.1f} m outside allowed altitude range '
                f'[-{self.max_alt_m:.1f}, -{self.min_alt_m:.1f}] m; '
                f'clamped to {clamped:.1f} m'
            )

        cmd[field] = clamped

    def _sanitize_speed(self, cmd: dict, warnings: list[str]) -> None:
        """Clamp a command's speed to the configured safe range."""
        if 'speed' not in cmd:
            return

        value = self._as_float(cmd['speed'])
        if value is None or not math.isfinite(value):
            return

        clamped = max(self.min_speed_mps, min(self.max_speed_mps, value))
        if clamped != value:
            warnings.append(
                f'speed={value:.1f} m/s outside allowed range '
                f'[{self.min_speed_mps:.1f}, {self.max_speed_mps:.1f}] m/s; '
                f'clamped to {clamped:.1f} m/s'
            )

        cmd['speed'] = clamped

    def _check_geofence(self, cmd: dict, warnings: list[str]) -> None:
        """Replace an out-of-fence position/orbit target with hold."""
        action = cmd.get('action')

        if action == 'position_ned' and ('x' in cmd or 'y' in cmd):
            x = self._as_float(cmd.get('x', 0.0))
            y = self._as_float(cmd.get('y', 0.0))
            if x is None or y is None:
                return
            if math.isfinite(x) and math.isfinite(y):
                radius = math.hypot(x, y)
                if radius > self.max_geofence_radius_m:
                    self._reject_for_geofence(
                        cmd, warnings, 'position_ned', x, y, radius
                    )

        elif action == 'orbit' and 'cx' in cmd and 'cy' in cmd:
            cx = self._as_float(cmd.get('cx'))
            cy = self._as_float(cmd.get('cy'))
            if cx is None or cy is None:
                return
            if math.isfinite(cx) and math.isfinite(cy):
                radius = math.hypot(cx, cy)
                if radius > self.max_geofence_radius_m:
                    self._reject_for_geofence(
                        cmd, warnings, 'orbit', cx, cy, radius
                    )

    def _reject_for_geofence(
        self,
        cmd: dict,
        warnings: list[str],
        action: str,
        x: float,
        y: float,
        radius: float,
    ) -> None:
        """Clear ``cmd`` in place and record a geofence warning."""
        warnings.append(
            f'Geofence violation: {action} target ({x:.1f}, {y:.1f}) is '
            f'{radius:.1f} m from the origin (limit '
            f'{self.max_geofence_radius_m:.1f} m); command replaced with hold'
        )
        cmd.clear()
        cmd['action'] = 'hold'

    @staticmethod
    def _as_float(value):
        """Return ``value`` as a float, or None when it is not numeric."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
