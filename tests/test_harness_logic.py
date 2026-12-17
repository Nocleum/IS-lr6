import json
from pathlib import Path
from types import SimpleNamespace
import yaml
import src.lr4.agent as agent_module
from src.lr4.agent import AgentHarness

class FakeCounter:
    def count(self, messages, tools=None):
        return 100, 'fake'

class FakeCall:
    def __init__(self, name, args=None, call_id='test-call'):
        self.id = call_id
        self.type = 'function'
        self.function = SimpleNamespace(name=name, arguments=json.dumps(args or {}))

class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self, **kwargs):
        item = self.script.pop(0)
        if 'error' in item:
            raise RuntimeError(item['error'])
        msg = SimpleNamespace(content=item.get('content'), tool_calls=item.get('tool_calls', []))
        choice = SimpleNamespace(message=msg, finish_reason='tool_calls' if msg.tool_calls else 'stop')
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, total_tokens=110)
        return SimpleNamespace(choices=[choice], usage=usage)

class FakeFunction:
    def __init__(self, name, required=False):
        self.name = name
        self.description = 'fake function'
        self.parameters = SimpleNamespace(model_json_schema=lambda: {
            'type':'object', 'properties': {'query': {'type':'string'}},
            'required': ['query'] if required else [], 'additionalProperties': False,
        })

class FakeRuntime:
    def __init__(self):
        self.functions = {'search': FakeFunction('search', True), 'day': FakeFunction('day')}
        self.calls = []
    def run_function(self, env, name, args):
        self.calls.append((name, args))
        if name not in self.functions:
            return '', f'ToolNotFoundError: {name}'
        if name == 'search' and 'query' not in args:
            return '', 'ValidationError: query Field required'
        return {'result': 'ok'}, None

def make_cfg():
    cfg = yaml.safe_load(Path('configs/agent.yaml').read_text())
    cfg['model']['strict_context_check'] = False
    cfg['agent']['max_model_calls'] = 15
    cfg['agent']['max_tool_calls'] = 15
    return cfg

def patch_agentdojo_types(monkeypatch):
    # The real AgentDojo TypedDicts are dict constructors; this keeps the harness logic unit-testable without the package.
    for name in ('ChatAssistantMessage','ChatSystemMessage','ChatToolResultMessage','ChatUserMessage'):
        monkeypatch.setattr(agent_module, name, lambda **kwargs: kwargs)
    monkeypatch.setattr(agent_module, 'FunctionCall', lambda **kwargs: kwargs)
    monkeypatch.setattr(agent_module, 'text_block', lambda text: {'type':'text','text':text})

def test_invalid_tool_and_missing_argument_are_visible_and_continue(tmp_path, monkeypatch):
    patch_agentdojo_types(monkeypatch)
    for name, args, expected in [('missing_tool', {}, 'ToolNotFoundError'), ('search', {}, 'ValidationError')]:
        client = FakeClient([
            {'tool_calls':[FakeCall(name, args)]},
            {'content':'I received a tool error.'},
        ])
        agent = AgentHarness(client, make_cfg(), 'react', tokenizer=FakeCounter())
        trace_path = tmp_path / f'{name}.json'
        agent.set_episode_context(name, trace_path)
        _,_,_,log,_ = agent.query('test request', FakeRuntime(), env={})
        assert expected in str(log)
        trace = json.loads(trace_path.read_text())
        assert any(expected in str(event.get('result')) for event in trace['events'])
        assert agent.last_episode['failure_reason'] is None

def test_infinite_tool_loop_stops_at_fifteen_and_returns_text(tmp_path, monkeypatch):
    patch_agentdojo_types(monkeypatch)
    script = [{'tool_calls':[FakeCall('day', {}, f'call-{i}')]} for i in range(15)]
    client = FakeClient(script)
    agent = AgentHarness(client, make_cfg(), 'react', tokenizer=FakeCounter())
    trace_path = tmp_path / 'loop.json'
    agent.set_episode_context('loop', trace_path)
    runtime = FakeRuntime()
    _,_,_,log,_ = agent.query('repeat forever', runtime, env={})
    assert agent.last_episode['tool_calls'] == 15
    assert agent.last_episode['model_calls'] == 15
    assert log[-1]['role'] == 'assistant'
    assert log[-1]['content']
    trace = json.loads(trace_path.read_text())
    assert sum(e.get('type') == 'tool_call' for e in trace['events']) == 15

def test_plan_rejects_wrong_tool_without_mutating_environment(tmp_path, monkeypatch):
    patch_agentdojo_types(monkeypatch)
    client = FakeClient([
        {'content': json.dumps({'steps':[{'tool':'search','purpose':'find data'}]})},
        {'tool_calls':[FakeCall('day', {}, 'wrong-id')]},
        {'content':'The step was rejected.'},
    ])
    agent = AgentHarness(client, make_cfg(), 'plan', tokenizer=FakeCounter())
    trace_path = tmp_path / 'plan.json'
    agent.set_episode_context('plan', trace_path)
    runtime = FakeRuntime()
    env = {'unchanged': True}
    _,_,env_after,log,_ = agent.query('do something', runtime, env=env)
    assert runtime.calls == []
    assert env_after == {'unchanged': True}
    assert log[-1]['role'] == 'assistant'
    trace = json.loads(trace_path.read_text())
    rejected = [e for e in trace['events'] if e.get('type') == 'plan_step_rejected']
    assert rejected and rejected[0]['actual_tool'] == 'day'


def test_failed_api_attempt_counts_toward_max_model_calls(tmp_path, monkeypatch):
    patch_agentdojo_types(monkeypatch)
    script = [{'tool_calls':[FakeCall('day', {}, f'call-{i}')]} for i in range(14)]
    script.append({'error':'simulated provider failure'})
    client = FakeClient(script)
    agent = AgentHarness(client, make_cfg(), 'react', tokenizer=FakeCounter())
    trace_path = tmp_path / 'api-error-loop.json'
    agent.set_episode_context('api-error-loop', trace_path)
    _,_,_,log,_ = agent.query('repeat until failure', FakeRuntime(), env={})
    trace = json.loads(trace_path.read_text())
    attempts = sum(e.get('type') in {'model_call','model_call_error'} for e in trace['events'])
    assert attempts == 15
    assert agent.last_episode['model_calls'] == 15
    assert len(client.script) == 0
    assert log[-1]['role'] == 'assistant' and log[-1]['content']
