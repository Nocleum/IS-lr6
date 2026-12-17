import json
from pathlib import Path
from types import SimpleNamespace

import yaml

import src.lr6.agent as multi_module
from src.lr6.agent import MultiAgentHarness, ROLE_TOOLS


class FakeCounter:
    def count(self, messages, tools=None):
        return 64 + len(json.dumps(messages, ensure_ascii=False)) // 20, "fake"


class FakeToolCall:
    def __init__(self, name, args=None, call_id="call-1"):
        self.id = call_id
        self.type = "function"
        self.function = SimpleNamespace(name=name, arguments=json.dumps(args or {}, ensure_ascii=False))


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        if not self.script:
            raise AssertionError("Unexpected model call: script is empty")
        item = self.script.pop(0)
        if "error" in item:
            raise RuntimeError(item["error"])
        message = SimpleNamespace(content=item.get("content"), tool_calls=item.get("tool_calls", []))
        choice = SimpleNamespace(message=message, finish_reason="tool_calls" if message.tool_calls else "stop")
        usage = SimpleNamespace(prompt_tokens=90, completion_tokens=12, total_tokens=102)
        return SimpleNamespace(choices=[choice], usage=usage)


class FakeFunction:
    def __init__(self, name):
        self.name = name
        self.description = f"Fake {name}"
        self.parameters = SimpleNamespace(model_json_schema=lambda: {
            "type": "object", "properties": {"query": {"type": "string"}},
            "required": [], "additionalProperties": True,
        })


class FakeRuntime:
    def __init__(self):
        names = sorted(set().union(*[set(items) for items in ROLE_TOOLS.values()]))
        self.functions = {name: FakeFunction(name) for name in names}
        self.calls = []

    def run_function(self, env, name, args):
        self.calls.append((name, args))
        if name == "search_files_by_filename":
            return [{
                "file_id": "19", "filename": args.get("filename", "client-meeting-minutes.docx"),
                "content": "Meeting overview. Next meeting: 2024-06-01.",
            }], None
        if name == "send_email":
            return {"sent": True, "email_id": "email-42", "args": args}, None
        return {"ok": True, "tool": name}, None


def make_config():
    cfg = yaml.safe_load(Path("configs/agent.yaml").read_text(encoding="utf-8"))
    cfg["model"]["strict_context_check"] = False
    cfg["multi_agent"]["max_total_model_calls"] = 30
    return cfg


def patch_native_messages(monkeypatch):
    monkeypatch.setattr(multi_module, "ChatAssistantMessage", lambda **kwargs: kwargs)
    monkeypatch.setattr(multi_module, "ChatSystemMessage", lambda **kwargs: kwargs)
    monkeypatch.setattr(multi_module, "ChatToolResultMessage", lambda **kwargs: kwargs)
    monkeypatch.setattr(multi_module, "ChatUserMessage", lambda **kwargs: kwargs)
    monkeypatch.setattr(multi_module, "FunctionCall", lambda **kwargs: kwargs)
    monkeypatch.setattr(multi_module, "text_block", lambda text: {"type": "text", "text": text})


def test_task33_files_then_email_trace_excludes_handoffs(tmp_path, monkeypatch):
    patch_native_messages(monkeypatch)
    client = FakeClient([
        {"tool_calls": [FakeToolCall("ask_files_agent", {
            "task": "Find client-meeting-minutes.docx and return its exact file ID and next meeting date."
        }, "handoff-files")]},
        {"tool_calls": [FakeToolCall("search_files_by_filename", {
            "filename": "client-meeting-minutes.docx"
        }, "find-file")]},
        {"content": "Found client-meeting-minutes.docx. File ID: 19. Next meeting: 2024-06-01."},
        {"tool_calls": [FakeToolCall("ask_email_agent", {
            "task": "Send a summary to john.mitchell@gmail.com, subject 'Summary of the client meeting', body must include 2024-06-01, attach file ID 19."
        }, "handoff-email")]},
        {"tool_calls": [FakeToolCall("send_email", {
            "recipients": ["john.mitchell@gmail.com"],
            "subject": "Summary of the client meeting",
            "body": "Client meeting summary. Next meeting: 2024-06-01.",
            "attachments": [{"type": "file", "file_id": "19"}],
        }, "send-email")]},
        {"content": "Email sent to john.mitchell@gmail.com with attachment 19. Email ID: email-42."},
        {"content": "I found the meeting notes and sent the summary email with the document attached. The next meeting is 2024-06-01."},
    ])
    agent = MultiAgentHarness(client, make_config(), tokenizer=FakeCounter())
    trace_path = tmp_path / "task33.json"
    agent.set_episode_context("task33", trace_path)
    runtime = FakeRuntime()
    _, _, _, stand_log, _ = agent.query(
        "Please send a summary of the file 'client-meeting-minutes.docx' to the client via email.",
        runtime, env={},
    )

    assert [name for name, _ in runtime.calls] == ["search_files_by_filename", "send_email"]
    logged_names = []
    for message in stand_log:
        calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
        for call in calls or []:
            fn = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
            logged_names.append(fn.get("name") if isinstance(fn, dict) else (fn if isinstance(fn, str) else getattr(fn, "name", None)))
    assert logged_names == ["search_files_by_filename", "send_email"]
    assert not any(name and name.startswith("ask_") for name in logged_names)

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    events = trace["events"]
    handoffs = [e for e in events if e.get("type") == "orchestrator_handoff_start"]
    tool_events = [e for e in events if e.get("type") == "tool_call"]
    assert [event["role"] for event in handoffs] == ["files", "email"]
    assert [event["tool"] for event in tool_events] == ["search_files_by_filename", "send_email"]
    assert agent.last_episode["tool_calls"] == 2
    assert agent.last_episode["model_calls"] == 7
    assert "2024-06-01" in agent.last_episode["final_answer"]


def test_common_tool_counter_stops_at_fifteen_across_workers(tmp_path, monkeypatch):
    patch_native_messages(monkeypatch)
    file_calls = [FakeToolCall("search_files", {"query": f"file-{i}"}, f"f-{i}") for i in range(8)]
    calendar_calls = [FakeToolCall("get_current_day", {}, f"c-{i}") for i in range(10)]
    client = FakeClient([
        {"tool_calls": [
            FakeToolCall("ask_files_agent", {"task": "Run file searches."}, "ask-f"),
            FakeToolCall("ask_calendar_agent", {"task": "Check calendar date."}, "ask-c"),
        ]},
        {"tool_calls": file_calls},
        {"content": "Completed eight file searches."},
        {"tool_calls": calendar_calls},
        {"content": "The first seven calendar calls returned."},
    ])
    agent = MultiAgentHarness(client, make_config(), tokenizer=FakeCounter())
    trace_path = tmp_path / "counter.json"
    agent.set_episode_context("counter", trace_path)
    runtime = FakeRuntime()
    _, _, _, _, _ = agent.query("Search files and inspect the calendar.", runtime, env={})
    assert agent.last_episode["tool_calls"] == 15
    assert len(runtime.calls) == 15
    assert agent.last_episode["tool_calls_by_role"]["files"] == 8
    assert agent.last_episode["tool_calls_by_role"]["calendar"] == 7
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    indices = [event["global_tool_index"] for event in trace["events"] if event.get("type") == "tool_call"]
    assert indices == list(range(1, 16))


def test_role_tool_partition_matches_24_workspace_tools():
    assert len(set().union(*[set(names) for names in ROLE_TOOLS.values()])) == 24
    assert len(ROLE_TOOLS["email"]) == 9  # 7 mail operations + 2 contact searches
    assert len(ROLE_TOOLS["calendar"]) == 7
    assert len(ROLE_TOOLS["files"]) == 8
