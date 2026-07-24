"""Unit tests for LLMClient and MissionQueue.

HTTP is monkeypatched at ``urllib.request.urlopen``; no Ollama/OpenAI server,
ROS2, or PX4 installation is required.
"""

import json
import urllib.request
from types import SimpleNamespace

import pytest

from aeromind.llm_client import KNOWN_ACTIONS, LLMClient
from aeromind.mission_queue import MissionQueue


# ─── HTTP mocks ──────────────────────────────────────────────────────────


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode('utf-8')

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def _install_responses(monkeypatch, responses):
    """Queue provider responses and capture every urllib request."""
    pending = list(responses)
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append({'request': req, 'timeout': timeout})
        if not pending:
            raise AssertionError('unexpected extra HTTP request')
        return _FakeResponse(pending.pop(0))

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    return calls


def _ollama_response(content):
    return {'message': {'content': content}}


def _openai_response(content):
    return {'choices': [{'message': {'content': content}}]}


def _request_json(call):
    return json.loads(call['request'].data.decode('utf-8'))


def _translator(target=(0.0, 0.0, -10.0), square_active=False):
    return SimpleNamespace(
        target_x=target[0],
        target_y=target[1],
        target_z=target[2],
        square_active=square_active,
    )


# ─── LLMClient: providers ───────────────────────────────────────────────


def test_ollama_request_and_parse(monkeypatch):
    calls = _install_responses(
        monkeypatch, [_ollama_response('{"action": "hold"}')]
    )
    client = LLMClient(
        provider='ollama',
        base_url='http://localhost:11434/',
        model='test-model',
        timeout_sec=12.5,
    )

    assert client.ask('state', 'hold still', '[]') == {'action': 'hold'}

    assert len(calls) == 1
    req = calls[0]['request']
    assert req.full_url == 'http://localhost:11434/api/chat'
    assert req.get_method() == 'POST'
    assert calls[0]['timeout'] == pytest.approx(12.5)

    body = _request_json(calls[0])
    assert body['model'] == 'test-model'
    assert body['stream'] is False
    assert body['format'] == 'json'
    assert body['options']['temperature'] == pytest.approx(0.2)
    assert body['messages'][0]['role'] == 'system'
    assert body['messages'][-1]['content'].startswith('USER MISSION: hold still')


def test_openai_compatible_request_and_parse(monkeypatch):
    monkeypatch.setenv('DRONE_TEST_KEY', 'secret-token')
    calls = _install_responses(
        monkeypatch, [_openai_response('{"action": "rtl"}')]
    )
    client = LLMClient(
        provider='openai_compatible',
        base_url='https://llm.example.test/v1/',
        model='gpt-test',
        api_key_env='DRONE_TEST_KEY',
        timeout_sec=5.0,
    )

    assert client.ask('state', 'come home', '[]') == {'action': 'rtl'}

    req = calls[0]['request']
    assert req.full_url == 'https://llm.example.test/v1/chat/completions'
    assert req.get_header('Authorization') == 'Bearer secret-token'
    assert calls[0]['timeout'] == pytest.approx(5.0)

    body = _request_json(calls[0])
    assert body['model'] == 'gpt-test'
    assert body['stream'] is False
    assert body['temperature'] == pytest.approx(0.2)


def test_openai_compatible_requires_api_key(monkeypatch):
    monkeypatch.delenv('DRONE_MISSING_KEY', raising=False)
    client = LLMClient(
        provider='openai_compatible',
        base_url='https://llm.example.test/v1',
        api_key_env='DRONE_MISSING_KEY',
    )

    with pytest.raises(ValueError, match='DRONE_MISSING_KEY'):
        client.ask('state', 'hold', '[]')


def test_openai_compatible_default_base_url():
    client = LLMClient(provider='openai_compatible')
    assert client.base_url == 'https://api.openai.com/v1'


def test_ollama_default_base_url():
    client = LLMClient()
    assert client.base_url == 'http://localhost:11434'


def test_legacy_ollama_url_alias():
    client = LLMClient(ollama_url='http://legacy.test:1234')
    assert client.base_url == 'http://legacy.test:1234'


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match='provider'):
        LLMClient(provider='unsupported_provider')


# ─── LLMClient: parsing and validation ─────────────────────────────────


def test_parse_and_validate_single_action():
    client = LLMClient()
    assert client.parse_and_validate('{"action": "land"}') == {
        'action': 'land'
    }


def test_parse_and_validate_strips_markdown_fences():
    client = LLMClient()
    parsed = client.parse_and_validate(
        '```json\n{"action": "hold", "thought": "done"}\n```'
    )
    assert parsed == {'action': 'hold', 'thought': 'done'}


def test_parse_and_validate_mission_envelope():
    client = LLMClient()
    text = json.dumps({
        'thought': 'arm then climb',
        'steps': [
            {'action': 'arm_offboard'},
            {'action': 'position_ned', 'x': 0, 'y': 0, 'z': -20},
        ],
    })
    parsed = client.parse_and_validate(text)
    assert [step['action'] for step in parsed['steps']] == [
        'arm_offboard',
        'position_ned',
    ]


def test_parse_and_validate_all_known_actions_accepted():
    client = LLMClient()
    for action in KNOWN_ACTIONS:
        assert client.parse_and_validate(
            json.dumps({'action': action})
        )['action'] == action


@pytest.mark.parametrize(
    'text',
    [
        'not json',
        '[]',
        '{}',
        '{"thought": "no action"}',
        '{"action": "fly_to_moon"}',
        '{"steps": []}',
        '{"steps": "hold"}',
        '{"steps": [{"action": "hold"}, {"thought": "missing"}]}',
        '{"steps": [{"action": "unknown"}]}',
    ],
)
def test_parse_and_validate_rejects_invalid_output(text):
    client = LLMClient()
    with pytest.raises(ValueError):
        client.parse_and_validate(text)


# ─── LLMClient: retry and history ──────────────────────────────────────


def test_ask_retries_once_with_validation_error(monkeypatch):
    calls = _install_responses(
        monkeypatch,
        [
            _ollama_response('this is not json'),
            _ollama_response('{"action": "hold"}'),
        ],
    )
    client = LLMClient()

    assert client.ask('state', 'hold', '[]') == {'action': 'hold'}
    assert len(calls) == 2

    retry_messages = _request_json(calls[1])['messages']
    assert retry_messages[-2]['role'] == 'assistant'
    assert retry_messages[-2]['content'] == 'this is not json'
    assert retry_messages[-1]['role'] == 'user'
    assert 'rejected' in retry_messages[-1]['content']
    assert 'invalid JSON' in retry_messages[-1]['content']


def test_ask_retries_unknown_action(monkeypatch):
    calls = _install_responses(
        monkeypatch,
        [
            _ollama_response('{"action": "fly_to_moon"}'),
            _ollama_response('{"action": "land"}'),
        ],
    )
    client = LLMClient()

    assert client.ask('state', 'land', '[]') == {'action': 'land'}
    assert len(calls) == 2
    retry_messages = _request_json(calls[1])['messages']
    assert 'unknown action' in retry_messages[-1]['content']


def test_ask_falls_back_to_hold_after_two_failures(monkeypatch):
    calls = _install_responses(
        monkeypatch,
        [
            _ollama_response('nope'),
            _ollama_response('{"action": "still_not_real"}'),
        ],
    )
    client = LLMClient()

    assert client.ask('state', 'do something', '[]') == {'action': 'hold'}
    assert len(calls) == 2
    assert client.history[-1] == {
        'role': 'assistant',
        'content': '{"action": "hold"}',
    }


def test_ask_accepts_mission_envelope(monkeypatch):
    mission = {
        'thought': 'take off then move north',
        'steps': [
            {'action': 'arm_offboard', 'alt_z': -20},
            {'action': 'position_ned', 'x': 30, 'y': 0, 'z': -20},
        ],
    }
    _install_responses(monkeypatch, [_ollama_response(json.dumps(mission))])
    client = LLMClient()

    assert client.ask('state', 'mission', '[]') == mission


def test_history_is_trimmed_to_max_turns(monkeypatch):
    _install_responses(
        monkeypatch,
        [_ollama_response('{"action": "hold"}')] * 6,
    )
    client = LLMClient(max_history_turns=2)

    for index in range(6):
        client.ask('state', f'command {index}', '[]')

    assert len(client.history) == 4
    assert client.history[-1]['role'] == 'assistant'


def test_reset_memory_clears_history(monkeypatch):
    _install_responses(monkeypatch, [_ollama_response('{"action": "hold"}')])
    client = LLMClient()
    client.ask('state', 'hold', '[]')
    assert client.history

    client.reset_memory()
    assert client.history == []


# ─── MissionQueue: loading and advancing ───────────────────────────────


def test_load_and_advance():
    queue = MissionQueue()
    loaded = queue.load([
        {'action': 'arm_offboard', 'alt_z': -20},
        {'action': 'position_ned', 'x': 10, 'y': 0, 'z': -20},
    ])

    assert loaded == 2
    assert queue.total_steps == 2
    assert queue.active_step is None
    assert queue.pending_count == 2

    assert queue.advance() == {'action': 'arm_offboard', 'alt_z': -20}
    assert queue.active_step == {'action': 'arm_offboard', 'alt_z': -20}
    assert queue.pending_count == 1
    assert len(queue) == 1


def test_advance_returns_none_when_empty():
    queue = MissionQueue()
    assert queue.advance() is None
    assert queue.active_step is None


def test_load_replaces_existing_queue():
    queue = MissionQueue()
    queue.load([{'action': 'hold'}, {'action': 'land'}])
    queue.advance()

    queue.load([{'action': 'rtl'}])
    assert queue.total_steps == 1
    assert queue.completed_steps == 0
    assert queue.active_step is None
    assert queue.advance() == {'action': 'rtl'}


@pytest.mark.parametrize(
    'steps',
    [
        'not-a-list',
        {'action': 'hold'},
        [None],
        [{}],
        [{'action': ''}],
        [{'action': 3}],
    ],
)
def test_load_rejects_invalid_steps(steps):
    queue = MissionQueue()
    with pytest.raises(ValueError):
        queue.load(steps)


def test_state_properties_return_copies():
    queue = MissionQueue()
    queue.load([{'action': 'hold'}, {'action': 'land'}])
    active = queue.advance()
    active['action'] = 'rtl'
    assert queue.active_step == {'action': 'hold'}

    pending = queue.pending_steps[0]
    pending['action'] = 'rtl'
    assert queue.pending_steps[0] == {'action': 'land'}


# ─── MissionQueue: completion rules ────────────────────────────────────


@pytest.mark.parametrize('action', ['arm_offboard', 'position_ned'])
def test_arrival_steps_complete_within_radius(action):
    queue = MissionQueue(arrival_radius_m=1.5)
    queue.load([{'action': action}, {'action': 'hold'}])
    queue.advance()
    translator = _translator(target=(0.0, 0.0, -10.0))

    # 1.0 m away in 3D
    assert queue.check_completion((0.0, 0.0, -9.0), translator, 0.0) is True
    assert queue.completed_steps == 1
    assert queue.active_step == {'action': 'hold'}


def test_arrival_step_requires_distance_below_radius():
    queue = MissionQueue(arrival_radius_m=1.5)
    queue.load([{'action': 'position_ned'}])
    queue.advance()
    translator = _translator(target=(0.0, 0.0, -10.0))

    assert queue.check_completion((0.0, 0.0, -8.4), translator, 0.0) is False
    assert queue.completed_steps == 0


def test_arrival_step_incomplete_without_position():
    queue = MissionQueue()
    queue.load([{'action': 'position_ned'}])
    queue.advance()
    assert queue.check_completion(None, _translator(), 0.0) is False
    assert queue.completed_steps == 0


def test_square_survey_completes_when_pattern_stops():
    queue = MissionQueue()
    queue.load([{'action': 'square_survey'}, {'action': 'hold'}])
    queue.advance()
    translator = _translator(square_active=True)

    assert queue.check_completion((0.0, 0.0, -10.0), translator, 1.0) is False
    translator.square_active = False
    assert queue.check_completion((0.0, 0.0, -10.0), translator, 2.0) is True
    assert queue.active_step == {'action': 'hold'}


def test_orbit_completes_after_duration_without_target_class():
    queue = MissionQueue()
    queue.load([
        {'action': 'orbit', 'duration_sec': 10.0},
        {'action': 'hold'},
    ])
    queue.advance()
    translator = _translator()

    assert queue.check_completion((0, 0, 0), translator, 9.9) is False
    assert queue.check_completion((0, 0, 0), translator, 10.0) is True
    assert queue.active_step == {'action': 'hold'}


def test_orbit_uses_default_duration_when_omitted():
    queue = MissionQueue(default_orbit_duration_sec=30.0)
    queue.load([{'action': 'orbit'}])
    queue.advance()
    translator = _translator()

    assert queue.check_completion((0, 0, 0), translator, 29.9) is False
    assert queue.check_completion((0, 0, 0), translator, 30.0) is True


def test_orbit_with_target_class_never_times_out():
    queue = MissionQueue()
    queue.load([{
        'action': 'orbit',
        'target_class': 'person',
        'duration_sec': 1.0,
    }])
    queue.advance()

    assert queue.check_completion(
        (0, 0, 0), _translator(), 99999.0
    ) is False
    assert queue.completed_steps == 0


def test_one_shot_command_completes_immediately():
    queue = MissionQueue()
    queue.load([
        {'action': 'set_speed', 'speed': 3.0},
        {'action': 'hold'},
    ])
    queue.advance()

    assert queue.check_completion(None, _translator(), 0.0) is True
    assert queue.active_step == {'action': 'hold'}


def test_check_completion_with_empty_queue_is_false():
    queue = MissionQueue()
    assert queue.check_completion((0, 0, 0), _translator(), 0.0) is False


def test_final_step_completion_leaves_queue_empty():
    queue = MissionQueue()
    queue.load([{'action': 'hold'}])
    queue.advance()

    assert queue.check_completion(None, _translator(), 0.0) is True
    assert queue.active_step is None
    assert queue.is_empty()
    assert queue.completed_steps == 1


def test_clear_discards_active_and_pending():
    queue = MissionQueue()
    queue.load([{'action': 'hold'}, {'action': 'land'}])
    queue.advance()

    assert queue.clear() == 2
    assert queue.is_empty()
    assert queue.active_step is None
    assert queue.total_steps == 0
    assert queue.completed_steps == 0


def test_active_elapsed_uses_injected_clock():
    now = [100.0]
    queue = MissionQueue(clock=lambda: now[0])
    queue.load([{'action': 'set_speed', 'speed': 3.0}])
    queue.advance()

    now[0] = 102.5
    assert queue.active_elapsed_sec == pytest.approx(2.5)
