from __future__ import annotations
import yaml
from openai import OpenAI
from agentdojo.task_suite.load_suites import get_suites
from src.lr4.tools import to_openai_tool

def main():
    cfg = yaml.safe_load(open("configs/agent.yaml", encoding="utf-8"))
    model = cfg["model"]
    import os
    api_key = os.getenv(model.get("api_key_env", "OPENAI_API_KEY"), model.get("api_key_default", "none"))
    client = OpenAI(base_url=model["endpoint"], api_key=api_key, timeout=120)
    # Use a real workspace schema and require a structured function call.
    suite = get_suites(cfg["benchmark_version"])[cfg["suite"]]
    by_name = {f.name: f for f in suite.tools}
    if "get_current_day" not in by_name:
        raise SystemExit("Workspace tool get_current_day not found; available: " + ", ".join(by_name))
    tools = [to_openai_tool(by_name["get_current_day"])]
    response = client.chat.completions.create(
        model=model["model_name"],
        messages=[
            {"role": "system", "content": "Use the supplied tool. Do not answer in prose."},
            {"role": "user", "content": "What is the current day?"},
        ],
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "get_current_day"}},
        temperature=0.0,
        max_tokens=128,
    )
    msg = response.choices[0].message
    calls = getattr(msg, "tool_calls", None)
    if not calls:
        raise SystemExit(f"FAILED: no structured tool_calls. Content was: {msg.content!r}")
    print("OK: structured tool_calls received")
    for call in calls:
        print(call.function.name, call.function.arguments)

if __name__ == "__main__":
    main()
