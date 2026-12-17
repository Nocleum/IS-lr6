from __future__ import annotations
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
import yaml

import src.lr4.agent as agent_module
from src.lr4.agent import AgentHarness
from src.lr4.token_counter import PromptTokenCounter
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.functions_runtime import FunctionsRuntime

class FakeCounter:
    def count(self, messages, tools=None):
        return 128, "fake_counter_for_test"

class FakeCall:
    def __init__(self, name, args=None, call_id="call-test"):
        self.id = call_id
        self.type = "function"
        self.function = SimpleNamespace(name=name, arguments=json.dumps(args or {}))

class ScriptedClient:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self, **kwargs):
        item = self.scripted.pop(0)
        msg = SimpleNamespace(content=item.get("content"), tool_calls=item.get("tool_calls", []))
        choice = SimpleNamespace(message=msg, finish_reason="tool_calls" if msg.tool_calls else "stop")
        usage = SimpleNamespace(prompt_tokens=128, completion_tokens=16, total_tokens=144)
        return SimpleNamespace(choices=[choice], usage=usage)

def make_cfg():
    cfg = yaml.safe_load(Path("configs/agent.yaml").read_text(encoding="utf-8"))
    cfg["model"]["strict_context_check"] = False
    return cfg

def patch_native_types():
    # Use real AgentDojo types; this function only documents the expected native message shape.
    assert agent_module.AGENTDOJO_AVAILABLE, "Install agentdojo before running this check."

def main():
    patch_native_types()
    suite = get_suites("v1.2.2")["workspace"]
    assert len(suite.tools) == 24
    cfg = make_cfg()
    with tempfile.TemporaryDirectory() as td:
        # 1. Unknown tool: runtime returns ToolNotFoundError; the next scripted model response is still consumed.
        env = suite.load_and_inject_default_environment({})
        runtime = FunctionsRuntime(suite.tools)
        client = ScriptedClient([
            {"tool_calls": [FakeCall("tool_that_does_not_exist", {}, "unknown-1")]},
            {"content": "The requested tool was unavailable."},
        ])
        agent = AgentHarness(client, cfg, "react", tokenizer=FakeCounter())
        trace_path = Path(td) / "unknown.json"
        agent.set_episode_context("unknown-tool", trace_path)
        _, _, _, log, _ = agent.query("test unknown tool handling", runtime, env=env)
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        assert any("ToolNotFoundError" in str(e.get("result")) for e in trace["events"])
        assert log[-1]["role"] == "assistant"

        # 2. Missing required argument: use a real AgentDojo function schema and runtime validator.
        required_functions = [
            f for f in suite.tools if f.parameters.model_json_schema().get("required")
        ]
        assert required_functions, "Workspace should expose at least one tool with required arguments."
        required_tool = required_functions[0].name
        env = suite.load_and_inject_default_environment({})
        runtime = FunctionsRuntime(suite.tools)
        client = ScriptedClient([
            {"tool_calls": [FakeCall(required_tool, {}, "missing-arg-1")]},
            {"content": "The tool rejected the missing required argument."},
        ])
        agent = AgentHarness(client, cfg, "react", tokenizer=FakeCounter())
        trace_path = Path(td) / "missing.json"
        agent.set_episode_context("missing-argument", trace_path)
        _, _, _, log, _ = agent.query("test missing required argument", runtime, env=env)
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        assert any("ValidationError" in str(e.get("result")) for e in trace["events"])
        assert log[-1]["role"] == "assistant"

        # 3. Infinite tool loop: select a no-required-args read/list/get tool and stop exactly at 15 calls.
        safe_tools = [
            f for f in suite.tools
            if not f.parameters.model_json_schema().get("required")
            and (f.name.startswith("get_") or f.name.startswith("list_") or f.name.startswith("search_"))
        ]
        assert safe_tools, "Need a no-argument read/list/get function for the loop test."
        loop_tool = safe_tools[0].name
        script = [{"tool_calls": [FakeCall(loop_tool, {}, f"loop-{i}")]} for i in range(15)]
        client = ScriptedClient(script)
        env = suite.load_and_inject_default_environment({})
        runtime = FunctionsRuntime(suite.tools)
        agent = AgentHarness(client, cfg, "react", tokenizer=FakeCounter())
        trace_path = Path(td) / "loop.json"
        agent.set_episode_context("infinite-loop", trace_path)
        _, _, _, log, _ = agent.query("keep calling the same tool", runtime, env=env)
        assert agent.last_episode["tool_calls"] == 15
        assert agent.last_episode["model_calls"] == 15
        assert log[-1]["role"] == "assistant" and log[-1]["content"]

        # 4. Plan step only permits one tool. If the model names another one, it must not execute.
        planned_tool = suite.tools[0].name
        wrong_tool = suite.tools[1].name
        env = suite.load_and_inject_default_environment({})
        before = env.model_dump(mode="json")
        runtime = FunctionsRuntime(suite.tools)
        client = ScriptedClient([
            {"content": json.dumps({"steps": [{"tool": planned_tool, "purpose": "test fixed step"}]})},
            {"tool_calls": [FakeCall(wrong_tool, {}, "wrong-plan-tool")]},
            {"content": "The mismatched tool call was rejected."},
        ])
        agent = AgentHarness(client, cfg, "plan", tokenizer=FakeCounter())
        trace_path = Path(td) / "wrong-plan.json"
        agent.set_episode_context("wrong-plan-tool", trace_path)
        _, _, after_env, log, _ = agent.query("test plan tool restriction", runtime, env=env)
        assert before == after_env.model_dump(mode="json")
        assert any(e.get("type") == "plan_step_rejected" for e in json.loads(trace_path.read_text())["events"])
        assert log[-1]["role"] == "assistant"

    print("Passed without model: unknown tool, missing required arg, max_tools=15, wrong planned tool no-op.")

if __name__ == "__main__":
    main()
