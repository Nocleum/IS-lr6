from __future__ import annotations
from typing import Any
import json

def to_openai_tool(function: Any) -> dict:
    parameters = function.parameters
    schema = parameters.model_json_schema()
    schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": function.name,
            "description": function.description,
            "parameters": schema,
        },
    }

def tool_map(runtime) -> dict[str, Any]:
    return dict(runtime.functions)

def stringify_tool_result(result: Any) -> str:
    try:
        from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
        return tool_result_to_str(result)
    except Exception:
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result, ensure_ascii=False, indent=2, default=str)
        except Exception:
            return str(result)

def parse_tool_arguments(raw: Any) -> dict:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except Exception as e:
        raise ValueError(f"Invalid JSON arguments: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return parsed
