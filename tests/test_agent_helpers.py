import json
import pytest
from src.lr4.tools import parse_tool_arguments
from src.lr4.agent import AgentHarness, PLAN_SCHEMA
from src.lr4.common import canonical_json

def test_tool_args_json():
    assert parse_tool_arguments('{"x": 1}') == {"x":1}
    with pytest.raises(ValueError):
        parse_tool_arguments('[1,2]')

def test_plan_schema_has_max_eight():
    assert PLAN_SCHEMA["properties"]["steps"]["maxItems"] == 8

def test_prompt_files_exist():
    from pathlib import Path
    assert Path("prompts/system_prompt.txt").exists()
    assert Path("prompts/plan_prompt.txt").exists()

def test_prepare_messages_reads_pydantic_style_text_blocks(tmp_path):
    from types import SimpleNamespace
    import yaml
    from pathlib import Path
    from src.lr4.agent import AgentHarness

    cfg = yaml.safe_load(Path('configs/agent.yaml').read_text(encoding='utf-8'))
    cfg['model']['strict_context_check'] = False
    class Counter:
        def count(self, messages, tools=None): return 1, 'test'
    agent = AgentHarness(object(), cfg, 'react', tokenizer=Counter())
    supplied = [SimpleNamespace(role='user', content=[SimpleNamespace(text='Prior context')])]
    chat = agent._prepare_messages('Current request', supplied)
    assert chat[0] == {'role': 'system', 'content': agent.system_prompt}
    assert chat[1] == {'role': 'user', 'content': 'Prior context'}
    assert chat[2] == {'role': 'user', 'content': 'Current request'}
