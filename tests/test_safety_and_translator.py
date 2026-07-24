"""Unit tests for SafetyGuard and CommandTranslator.

Runs without ROS2/PX4: ``conftest.py`` installs a minimal ``px4_msgs`` stub
before these modules are imported.
"""

import math

import pytest

from aeromind.command_translator import (
    MAV_CMD_COMPONENT_ARM_DISARM,
    MAV_CMD_DO_CHANGE_SPEED,
    MAV_CMD_DO_SET_MODE,
    MAV_CMD_NAV_LAND,
    MAV_CMD_NAV_RETURN_TO_LAUNCH,
    CommandTranslator,
)
from aeromind.safety_guard import SafetyGuard


SQUARE_CORNERS = [
    (5.0, 5.0),
    (5.0, -5.0),
    (-5.0, -5.0),
    (-5.0, 5.0),
]


def _commands(messages):
    """Return just the PX4 messages from translator ``(topic, msg)`` tuples."""
    return [msg for _, msg in messages]


# ─── SafetyGuard: altitude ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ('field', 'value', 'expected'),
    [
        ('z', 20.0, -20.0),
        ('alt_z', 150.0, -120.0),
        ('z', -3.0, -5.0),
        ('alt_z', -500.0, -120.0),
        ('z', -30.0, -30.0),
        ('alt_z', -5.0, -5.0),
        ('alt_z', -120.0, -120.0),
    ],
)
def test_altitude_is_converted_to_ned_and_clamped(field, value, expected):
    guard = SafetyGuard()
    safe, _ = guard.validate(
        {'action': 'position_ned', 'x': 0.0, 'y': 0.0, field: value}
    )
    assert safe[field] == pytest.approx(expected)


def test_positive_altitude_is_flipped_with_warning():
    guard = SafetyGuard()
    safe, warnings = guard.validate({'action': 'arm_offboard', 'alt_z': 20.0})
    assert safe['alt_z'] == pytest.approx(-20.0)
    assert any('positive' in warning for warning in warnings)


def test_altitude_inside_range_produces_no_warning():
    guard = SafetyGuard()
    _, warnings = guard.validate(
        {'action': 'position_ned', 'x': 0.0, 'y': 0.0, 'z': -30.0}
    )
    assert warnings == []


def test_custom_altitude_limits():
    guard = SafetyGuard(min_alt_m=10.0, max_alt_m=50.0)
    safe, warnings = guard.validate(
        {'action': 'position_ned', 'x': 0.0, 'y': 0.0, 'z': -100.0}
    )
    assert safe['z'] == pytest.approx(-50.0)
    assert any('altitude' in warning for warning in warnings)

    safe, _ = guard.validate(
        {'action': 'position_ned', 'x': 0.0, 'y': 0.0, 'z': -2.0}
    )
    assert safe['z'] == pytest.approx(-10.0)


# ─── SafetyGuard: speed ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (20.0, 10.0),
        (10.0, 10.0),
        (0.0, 0.5),
        (-3.0, 0.5),
        (0.5, 0.5),
        (4.0, 4.0),
    ],
)
def test_speed_is_clamped(value, expected):
    guard = SafetyGuard()
    safe, warnings = guard.validate({'action': 'set_speed', 'speed': value})
    assert safe['speed'] == pytest.approx(expected)
    if value == expected:
        assert warnings == []
    else:
        assert any('speed' in warning for warning in warnings)


def test_custom_speed_limit():
    guard = SafetyGuard(max_speed_mps=3.0)
    safe, warnings = guard.validate({'action': 'orbit', 'speed': 9.0})
    assert safe['speed'] == pytest.approx(3.0)
    assert any('speed' in warning for warning in warnings)


# ─── SafetyGuard: geofence ───────────────────────────────────────────────


@pytest.mark.parametrize(
    'cmd',
    [
        {'action': 'position_ned', 'x': 300.0, 'y': 0.0, 'z': -20.0},
        {'action': 'position_ned', 'x': 200.0, 'y': 200.0, 'z': -20.0},
        {
            'action': 'orbit',
            'cx': 200.0,
            'cy': 200.0,
            'alt_z': -30.0,
            'radius': 10.0,
        },
    ],
)
def test_geofence_violation_replaces_command_with_hold(cmd):
    guard = SafetyGuard()
    safe, warnings = guard.validate(cmd)
    assert safe == {'action': 'hold'}
    assert any('geofence violation' in warning.lower() for warning in warnings)


@pytest.mark.parametrize(
    'cmd',
    [
        {'action': 'position_ned', 'x': 250.0, 'y': 0.0, 'z': -20.0},
        {'action': 'orbit', 'cx': 0.0, 'cy': 250.0, 'alt_z': -30.0},
        {'action': 'position_ned', 'x': 100.0, 'y': 100.0, 'z': -20.0},
    ],
)
def test_geofence_boundary_and_inside_targets_are_allowed(cmd):
    guard = SafetyGuard()
    safe, warnings = guard.validate(cmd)
    assert safe['action'] == cmd['action']
    assert warnings == []


def test_custom_geofence_radius():
    guard = SafetyGuard(max_geofence_radius_m=50.0)
    safe, warnings = guard.validate(
        {'action': 'position_ned', 'x': 51.0, 'y': 0.0, 'z': -20.0}
    )
    assert safe == {'action': 'hold'}
    assert any('geofence' in warning.lower() for warning in warnings)


def test_position_ned_without_coordinates_is_not_geofenced():
    guard = SafetyGuard()
    safe, warnings = guard.validate({'action': 'position_ned', 'z': -20.0})
    assert safe['action'] == 'position_ned'
    assert warnings == []


def test_hold_and_land_are_not_geofenced():
    guard = SafetyGuard()
    for cmd in ({'action': 'hold'}, {'action': 'land'}, {'action': 'rtl'}):
        safe, warnings = guard.validate(cmd)
        assert safe == cmd
        assert warnings == []


# ─── SafetyGuard: copy semantics ─────────────────────────────────────────


def test_validate_does_not_mutate_the_input_command():
    guard = SafetyGuard()
    cmd = {'action': 'position_ned', 'x': 300.0, 'y': 0.0, 'z': 20.0}
    original = dict(cmd)

    safe, _ = guard.validate(cmd)

    assert cmd == original
    assert safe is not cmd
    assert safe == {'action': 'hold'}


# ─── CommandTranslator: arm + takeoff ────────────────────────────────────


def test_arm_offboard_with_alt_z_sets_climb_target_and_commands():
    translator = CommandTranslator()
    messages = translator.process_command(
        {'action': 'arm_offboard', 'alt_z': -20.0}
    )

    assert translator.target_z == pytest.approx(-20.0)
    assert [msg.command for msg in _commands(messages)] == [
        MAV_CMD_COMPONENT_ARM_DISARM,
        MAV_CMD_DO_SET_MODE,
    ]
    assert all(topic == '/fmu/in/vehicle_command' for topic, _ in messages)
    assert messages[1][1].param2 == pytest.approx(6.0)


def test_arm_offboard_flips_positive_alt_z_to_negative():
    translator = CommandTranslator()
    translator.process_command({'action': 'arm_offboard', 'alt_z': 20.0})
    assert translator.target_z == pytest.approx(-20.0)


def test_arm_offboard_without_alt_z_keeps_current_target():
    translator = CommandTranslator()
    original_target_z = translator.target_z

    translator.process_command({'action': 'arm_offboard'})

    assert translator.target_z == pytest.approx(original_target_z)


def test_legacy_takeoff_alias_still_sets_altitude():
    translator = CommandTranslator()
    translator.process_command({'action': 'takeoff', 'alt': 15.0})
    assert translator.target_z == pytest.approx(-15.0)


# ─── CommandTranslator: set_speed ────────────────────────────────────────


def test_set_speed_emits_do_change_speed():
    translator = CommandTranslator()
    messages = translator.process_command({'action': 'set_speed', 'speed': 3.5})

    assert translator.target_speed == pytest.approx(3.5)
    assert translator.orbit_speed == pytest.approx(3.5)
    assert len(messages) == 1

    topic, msg = messages[0]
    assert topic == '/fmu/in/vehicle_command'
    assert msg.command == MAV_CMD_DO_CHANGE_SPEED
    assert msg.param1 == pytest.approx(1.0)   # groundspeed
    assert msg.param2 == pytest.approx(3.5)   # speed in m/s
    assert msg.param3 == pytest.approx(-1.0)  # leave throttle unchanged
    assert msg.from_external is True


def test_set_speed_defaults_to_five_mps():
    translator = CommandTranslator()
    _, msg = translator.process_command({'action': 'set_speed'})[0]
    assert msg.param2 == pytest.approx(5.0)


# ─── CommandTranslator: square survey ────────────────────────────────────


def _start_square(translator, loops=1):
    translator.target_x = 0.0
    translator.target_y = 0.0
    translator.process_command({
        'action': 'square_survey',
        'side': 10.0,
        'alt_z': -20.0,
        'speed': 2.0,
        'loops': loops,
    })


def _fly_corners(translator, corners):
    for x, y in corners:
        translator.update_position(x, y, -20.0)


def test_square_survey_single_loop_finishes_at_last_corner():
    translator = CommandTranslator()
    _start_square(translator, loops=1)

    assert translator.square_active is True
    assert (translator.target_x, translator.target_y) == SQUARE_CORNERS[0]

    _fly_corners(translator, SQUARE_CORNERS)

    assert translator.square_active is False
    assert translator.square_loops_done == 1
    assert (translator.target_x, translator.target_y) == SQUARE_CORNERS[-1]


def test_square_survey_two_loops_finishes_after_second_lap():
    translator = CommandTranslator()
    _start_square(translator, loops=2)

    _fly_corners(translator, SQUARE_CORNERS)
    assert translator.square_active is True
    assert translator.square_loops_done == 1
    assert (translator.target_x, translator.target_y) == SQUARE_CORNERS[0]

    _fly_corners(translator, SQUARE_CORNERS)
    assert translator.square_active is False
    assert translator.square_loops_done == 2
    assert (translator.target_x, translator.target_y) == SQUARE_CORNERS[-1]


def test_square_survey_loops_are_at_least_one():
    translator = CommandTranslator()
    _start_square(translator, loops=0)
    assert translator.square_loops == 1


def test_square_setpoint_stays_on_current_waypoint_until_feedback_advances():
    translator = CommandTranslator()
    _start_square(translator)

    first = translator.get_setpoint_tick()
    second = translator.get_setpoint_tick(dt=1.0)

    for msg in (first, second):
        assert list(msg.position) == pytest.approx([5.0, 5.0, -20.0])

    translator.update_position(5.0, 5.0, -20.0)
    third = translator.get_setpoint_tick()
    assert list(third.position) == pytest.approx([5.0, -5.0, -20.0])


def test_legacy_square_alias_uses_positive_altitude():
    translator = CommandTranslator()
    translator.process_command({
        'action': 'square',
        'side': 10.0,
        'alt': 25.0,
        'speed': 3.0,
    })
    assert translator.square_alt_z == pytest.approx(-25.0)


# ─── CommandTranslator: orbit tick period ────────────────────────────────


def test_orbit_setpoint_uses_supplied_dt():
    translator = CommandTranslator()
    translator.process_command({
        'action': 'orbit',
        'cx': 0.0,
        'cy': 0.0,
        'alt_z': -30.0,
        'radius': 10.0,
        'speed': 5.0,
    })

    dt = 0.5
    msg = translator.get_setpoint_tick(dt=dt)
    angle = (5.0 / 10.0) * dt

    assert msg.position[0] == pytest.approx(10.0 * math.cos(angle))
    assert msg.position[1] == pytest.approx(10.0 * math.sin(angle))
    assert msg.position[2] == pytest.approx(-30.0)


def test_orbit_setpoint_default_dt_is_point_one():
    translator = CommandTranslator()
    translator.process_command({
        'action': 'orbit',
        'cx': 0.0,
        'cy': 0.0,
        'alt_z': -30.0,
        'radius': 10.0,
        'speed': 5.0,
    })

    msg = translator.get_setpoint_tick()
    angle = (5.0 / 10.0) * 0.1

    assert msg.position[0] == pytest.approx(10.0 * math.cos(angle))
    assert msg.position[1] == pytest.approx(10.0 * math.sin(angle))


# ─── CommandTranslator: other behavior ───────────────────────────────────


def test_position_ned_sets_target_and_yaw():
    translator = CommandTranslator()
    translator.process_command({
        'action': 'position_ned',
        'x': 12.0,
        'y': -4.0,
        'z': -25.0,
        'yaw_rad': 1.5,
    })

    assert translator.target_x == pytest.approx(12.0)
    assert translator.target_y == pytest.approx(-4.0)
    assert translator.target_z == pytest.approx(-25.0)
    assert translator.target_yaw == pytest.approx(1.5)
    assert translator.orbiting is False
    assert translator.square_active is False


def test_land_and_rtl_emit_vehicle_commands():
    translator = CommandTranslator()

    land_msg = translator.process_command({'action': 'land'})[0][1]
    rtl_msg = translator.process_command({'action': 'rtl'})[0][1]

    assert land_msg.command == MAV_CMD_NAV_LAND
    assert rtl_msg.command == MAV_CMD_NAV_RETURN_TO_LAUNCH


def test_guarded_command_can_be_translated_directly():
    guard = SafetyGuard()
    safe_cmd, warnings = guard.validate(
        {'action': 'arm_offboard', 'alt_z': 20.0}
    )
    assert warnings

    translator = CommandTranslator()
    translator.process_command(safe_cmd)

    assert translator.target_z == pytest.approx(-20.0)
