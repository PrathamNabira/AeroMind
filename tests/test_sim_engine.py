"""Smoke and integration tests for SimEngine and the Flask Web GCS."""

import json
import math
import sys
import urllib.request
from pathlib import Path

import pytest

from aeromind.sim_engine import SimEngine, resolve_llm_config

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_sim_gcs import create_app  # noqa: E402


def _step_until(sim: SimEngine, predicate, max_steps: int = 1200, dt: float = 0.1) -> bool:
    """Advance ``sim`` deterministically until ``predicate(state)`` holds."""
    for _ in range(max_steps):
        state = sim.step(dt)
        if predicate(state):
            return True
    return False


def test_multistep_mission_takeoff_position_rtl(tmp_path):
    """Verify full takeoff -> position_ned -> rtl mission execution and JSONL logs."""
    sim = SimEngine(llm_provider='mock', log_dir=tmp_path)
    try:
        result = sim.execute_command({
            'thought': 'Climb to 20m, fly 25m north, then return to launch.',
            'steps': [
                {'action': 'takeoff', 'alt': 20.0},
                {'action': 'position_ned', 'x': 25.0, 'y': 0.0, 'z': -20.0},
                {'action': 'rtl'},
            ],
        })
        assert result['status'] == 'ok'
        assert result['total_steps'] == 3
        assert sim.armed is True
        assert sim.mode == 'OFFBOARD'

        # Step 1 completes around z=-20m -> step 2 (position_ned) starts.
        assert _step_until(
            sim,
            lambda s: (
                s['mission']['active_step'] is not None
                and s['mission']['active_step']['action'] == 'position_ned'
            ),
            max_steps=200,
        )
        assert sim.get_state()['position']['alt_agl'] >= 18.5

        # Step 2 completes near (25, 0, -20) -> step 3 (rtl) starts.
        assert _step_until(sim, lambda s: s['mode'] == 'RTL', max_steps=200)
        assert sim.x >= 23.0

        # Step 3 flies home to (0, 0, 0), lands, and disarms into IDLE.
        assert _step_until(
            sim,
            lambda s: (not s['armed']) and s['mode'] == 'IDLE',
            max_steps=400,
        )

        final_state = sim.get_state()
        assert final_state['position']['x'] == pytest.approx(0.0, abs=0.1)
        assert final_state['position']['y'] == pytest.approx(0.0, abs=0.1)
        assert final_state['position']['alt_agl'] == pytest.approx(0.0, abs=0.1)
        assert final_state['battery_pct'] < 100.0
        assert final_state['mission']['active_step'] is None
        assert sim.mission.is_empty()
    finally:
        sim.stop()

    assert sim.log_path.exists()
    events = [
        json.loads(line)['event']
        for line in sim.log_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    assert 'mission_started' in events
    assert 'step_completed' in events
    assert 'mission_complete' in events
    assert 'rtl_complete' in events
    assert 'telemetry' in events


def test_geofence_rejection_in_sim_engine(tmp_path):
    """Verify SafetyGuard rejects out-of-fence targets and holds safely."""
    sim = SimEngine(llm_provider='mock', log_dir=tmp_path)
    try:
        # Direct command beyond 250 m geofence.
        res = sim.execute_command({
            'action': 'position_ned',
            'x': 300.0,
            'y': 0.0,
            'z': -20.0,
        })
        assert res['action'] == 'hold'
        assert any('geofence violation' in w.lower() for w in res['warnings'])

        # Natural-language preset command through mock LLMClient -> SafetyGuard.
        preset_res = sim.send_command('Test geofence block', sync=True)
        assert preset_res['action'] == 'hold'
        assert any('geofence violation' in w.lower() for w in preset_res['warnings'])

        for _ in range(30):
            sim.step(0.1)

        state = sim.get_state()
        assert math.hypot(state['position']['x'], state['position']['y']) <= 250.0
        assert any(entry['category'] == 'SAFETY' for entry in state['logs'])
    finally:
        sim.stop()


def test_mock_preset_takeoff_and_square_survey(tmp_path):
    """Verify 'Take off 20m & 30m square' plans and executes through real LLMClient."""
    sim = SimEngine(llm_provider='mock', log_dir=tmp_path)
    try:
        res = sim.send_command('Take off 20m & 30m square', sync=True)
        assert res['status'] == 'ok'
        assert res['total_steps'] == 2
        assert len(sim.llm.history) == 2

        assert _step_until(sim, lambda s: s['mode'] == 'SQUARE', max_steps=150)
        assert _step_until(
            sim,
            lambda s: s['mode'] == 'OFFBOARD' and s['mission']['active_step'] is None,
            max_steps=600,
        )
        assert sim.get_state()['position']['alt_agl'] == pytest.approx(20.0, abs=0.5)
    finally:
        sim.stop()


def test_mock_yolo_detections_and_search_for_person(tmp_path):
    """Verify world object detection range/FOV and 'Search for person' target lock."""
    sim = SimEngine(llm_provider='mock', log_dir=tmp_path)
    try:
        # At (0, 0, -20) facing North (yaw=0): person at (20, 0) is within 25 m and ahead.
        sim.armed = True
        sim.mode = 'OFFBOARD'
        sim.z = -20.0
        sim.translator.target_z = -20.0
        sim.yaw = 0.0
        sim.step(0.1)
        classes_north = {d['class'] for d in sim.latest_detections}
        assert 'person' in classes_north
        assert 'car' not in classes_north

        # Facing East (yaw=pi/2): car at (0, 25) is within 25 m and ahead.
        sim.yaw = math.pi / 2.0
        sim.translator.target_yaw = math.pi / 2.0
        sim.step(0.1)
        classes_east = {d['class'] for d in sim.latest_detections}
        assert 'car' in classes_east
        assert 'person' not in classes_east

        # Facing South (yaw=pi): neither is in view.
        sim.yaw = math.pi
        sim.translator.target_yaw = math.pi
        sim.step(0.1)
        assert sim.latest_detections == []

        # Reset and run full 'Search for person' orbit mission.
        sim.reset()
        sim.send_command('Search for person', sync=True)
        assert _step_until(
            sim,
            lambda s: any(log['category'] == 'TARGET' for log in s['logs']),
            max_steps=600,
        )
        state = sim.get_state()
        assert state['orbit']['active'] is False
        assert state['mission']['active_step'] is None
    finally:
        sim.stop()


def test_low_battery_failsafe_and_emergency_controls(tmp_path):
    """Verify latched low-battery RTL and immediate emergency hold/land."""
    sim = SimEngine(llm_provider='mock', low_battery_rtl_pct=20.0, log_dir=tmp_path)
    try:
        sim.execute_command({'action': 'arm_offboard', 'alt_z': -20.0})
        _step_until(sim, lambda s: s['position']['alt_agl'] >= 19.0, max_steps=100)
        sim.execute_command({'action': 'position_ned', 'x': 40.0, 'y': 0.0, 'z': -20.0})
        _step_until(sim, lambda s: s['position']['x'] >= 20.0, max_steps=150)

        sim.battery_pct = 19.5
        sim.step(0.1)
        assert sim.mode == 'RTL'

        sim.emergency_action('hold')
        assert sim.mode == 'OFFBOARD'

        sim.emergency_action('land')
        assert sim.mode == 'LANDING'
        assert _step_until(sim, lambda s: not s['armed'], max_steps=200)
    finally:
        sim.stop()


def test_resolve_llm_config_and_openai_provider(monkeypatch, tmp_path):
    """Verify env-var provider resolution and real openai_compatible LLMClient path."""
    monkeypatch.delenv('LLM_PROVIDER', raising=False)
    monkeypatch.delenv('DRONE_LLM_PROVIDER', raising=False)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('OLLAMA_URL', raising=False)
    monkeypatch.delenv('OLLAMA_HOST', raising=False)
    assert resolve_llm_config()['provider'] == 'mock'

    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    assert resolve_llm_config()['provider'] == 'openai_compatible'

    monkeypatch.setenv('LLM_PROVIDER', 'ollama')
    assert resolve_llm_config()['provider'] == 'ollama'

    class _FakeResp:
        def __init__(self, body):
            self._body = json.dumps(body).encode('utf-8')

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setenv('LLM_PROVIDER', 'openai_compatible')
    monkeypatch.setattr(
        urllib.request,
        'urlopen',
        lambda req, timeout=None: _FakeResp({
            'choices': [{
                'message': {
                    'content': json.dumps({
                        'thought': 'Climbing to 15m.',
                        'action': 'arm_offboard',
                        'alt_z': -15.0,
                    })
                }
            }]
        }),
    )

    sim = SimEngine(log_dir=tmp_path)
    try:
        assert sim.llm_provider == 'openai_compatible'
        res = sim.send_command('Take off to 15m', sync=True)
        assert res['action'] == 'arm_offboard'
        assert sim.armed is True
        assert sim.translator.target_z == pytest.approx(-15.0)
    finally:
        sim.stop()


def test_flask_web_gcs_api(tmp_path):
    """Verify Flask dashboard and /api/state, /api/command, /api/reset endpoints."""
    sim = SimEngine(llm_provider='mock', log_dir=tmp_path)
    app = create_app(sim)
    client = app.test_client()
    try:
        home_resp = client.get('/')
        assert home_resp.status_code == 200
        html = home_resp.get_data(as_text=True)
        assert 'mapCanvas' in html
        assert 'Take off 20m &amp; 30m square' in html
        assert 'Search for person' in html
        assert 'Test geofence block' in html
        assert 'HOLD' in html and 'RTL' in html and 'LAND' in html

        state_resp = client.get('/api/state')
        assert state_resp.status_code == 200
        assert state_resp.get_json()['mode'] == 'IDLE'

        bad_resp = client.post('/api/command', json={'command': '   '})
        assert bad_resp.status_code == 400

        cmd_resp = client.post(
            '/api/command',
            json={'command': 'Take off to 20m', 'sync': True},
        )
        assert cmd_resp.status_code == 200
        assert cmd_resp.get_json()['action'] == 'arm_offboard'
        assert client.get('/api/state').get_json()['armed'] is True

        em_resp = client.post('/api/command', json={'emergency': 'hold'})
        assert em_resp.status_code == 200
        assert em_resp.get_json()['action'] == 'hold'

        reset_resp = client.post('/api/reset')
        assert reset_resp.status_code == 200
        reset_data = reset_resp.get_json()
        assert reset_data['armed'] is False
        assert reset_data['mode'] == 'IDLE'
    finally:
        sim.stop()
