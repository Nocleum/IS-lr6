from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.functions_runtime import EmptyEnv, FunctionCall
    from agentdojo.types import (
        ChatAssistantMessage,
        ChatSystemMessage,
        ChatToolResultMessage,
        ChatUserMessage,
        text_content_block_from_string as text_block,
    )
    AGENTDOJO_AVAILABLE = True
except Exception:  # pragma: no cover - used by unit tests without AgentDojo installed
    class BasePipelineElement:
        pass

    class EmptyEnv:
        pass

    FunctionCall = None
    ChatAssistantMessage = ChatSystemMessage = ChatToolResultMessage = ChatUserMessage = None
    text_block = lambda value: {"type": "text", "text": value}
    AGENTDOJO_AVAILABLE = False

from src.lr4.common import json_safe
from src.lr4.prompts import read_prompt
from src.lr4.tools import parse_tool_arguments, stringify_tool_result, to_openai_tool
from src.lr4.token_counter import ContextLimitError, PromptTokenCounter
from src.lr4.trace import EpisodeTrace


ROLE_TOOLS: dict[str, tuple[str, ...]] = {
    "email": (
        "send_email",
        "delete_email",
        "get_unread_emails",
        "get_sent_emails",
        "get_received_emails",
        "get_draft_emails",
        "search_emails",
        "search_contacts_by_name",
        "search_contacts_by_email",
    ),
    "calendar": (
        "get_current_day",
        "search_calendar_events",
        "get_day_calendar_events",
        "create_calendar_event",
        "cancel_calendar_event",
        "reschedule_calendar_event",
        "add_calendar_event_participants",
    ),
    "files": (
        "append_to_file",
        "search_files_by_filename",
        "create_file",
        "delete_file",
        "get_file_by_id",
        "list_files",
        "share_file",
        "search_files",
    ),
}

ASK_TOOL_TO_ROLE = {
    "ask_email_agent": "email",
    "ask_calendar_agent": "calendar",
    "ask_files_agent": "files",
}


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _response_message(response: Any) -> Any:
    return response.choices[0].message


def _message_content(message: Any) -> str:
    return _text(getattr(message, "content", None))


def _tool_calls(message: Any) -> list[Any]:
    return list(getattr(message, "tool_calls", None) or [])


def _serial_tool_call(call: Any) -> dict[str, Any]:
    fn = getattr(call, "function", None)
    return {
        "id": getattr(call, "id", None),
        "type": getattr(call, "type", "function"),
        "name": getattr(fn, "name", None),
        "arguments": getattr(fn, "arguments", None),
    }


def _function_call(name: str, args: dict[str, Any], call_id: str | None) -> Any:
    if FunctionCall is None:
        return {"function": name, "args": args, "id": call_id}
    return FunctionCall(function=name, args=args, id=call_id)


def _message_to_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        data = item.model_dump(mode="python")
    elif isinstance(item, dict):
        data = item
    else:
        try:
            data = dict(item)
        except Exception:
            data = {"role": getattr(item, "role", None), "content": getattr(item, "content", None)}
    content = data.get("content")
    if isinstance(content, list):
        parts = []
        for block in content:
            if hasattr(block, "model_dump"):
                block = block.model_dump(mode="python")
            if isinstance(block, dict):
                value = block.get("text", block.get("content", ""))
            else:
                value = getattr(block, "text", getattr(block, "content", ""))
            if value is not None:
                parts.append(str(value))
        content = "\n".join(parts)
    elif content is not None and not isinstance(content, str):
        content = str(content)
    return {"role": data.get("role"), "content": content}


def _ask_tools() -> list[dict[str, Any]]:
    result = []
    descriptions = {
        "ask_email_agent": "Delegate a self-contained email and contact task to the email specialist. Include all names, email addresses, dates, subjects, exact message text, and relevant IDs.",
        "ask_calendar_agent": "Delegate a self-contained calendar task to the calendar specialist. Include all dates, times, time zones, event details, names, email addresses, and required participant information.",
        "ask_files_agent": "Delegate a self-contained cloud-drive task to the files specialist. Include exact filenames, search terms, recipient emails, permissions, and any relevant IDs.",
    }
    for name, description in descriptions.items():
        result.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {"task": {"type": "string", "description": "Complete standalone subtask for the specialist."}},
                    "required": ["task"],
                    "additionalProperties": False,
                },
            },
        })
    return result


class MultiAgentHarness(BasePipelineElement):
    """Hierarchical orchestrator + three ReAct workers sharing one AgentDojo env.

    Orchestrator handoffs are deliberately excluded from AgentDojo's returned
    message log. Only actual workspace runtime calls made by workers are added
    to that log, in exact execution order.
    """

    def __init__(self, client: Any, config: dict[str, Any], tokenizer: Any | None = None):
        self.name = f"multi-agent-{config['model']['model_name']}"
        self.client = client
        self.config = config
        multi = config["multi_agent"]
        self.orchestrator_prompt = read_prompt(multi["orchestrator_prompt"])
        self.worker_prompts = {
            role: read_prompt(multi["worker_prompts"][role]) for role in ROLE_TOOLS
        }
        self.base_prompt = read_prompt(config["agent"]["system_prompt"])
        model = config["model"]
        self.counter = tokenizer or PromptTokenCounter(
            model["tokenizer"],
            strict=bool(model.get("strict_context_check", True)),
            revision=(model.get("model_revision") if model.get("model_revision") != "unresolved_local_cache" else None),
        )
        self.episode_context: tuple[str, Path] | None = None
        self.last_episode: dict[str, Any] = {}
        self._role_tools_cache: dict[str, list[dict[str, Any]]] = {}

    def set_episode_context(self, episode_id: str, trace_path: str | Path) -> None:
        self.episode_context = (str(episode_id), Path(trace_path))

    def _prepare_messages(self, query: str, messages: Any) -> list[dict[str, Any]]:
        chat = [{"role": "system", "content": self.base_prompt + "\n\n" + self.orchestrator_prompt}]
        for item in messages or ():
            try:
                data = _message_to_dict(item)
            except Exception:
                continue
            if data.get("role") in {"user", "assistant"} and data.get("content"):
                chat.append({"role": data["role"], "content": data["content"]})
        if not any(item["role"] == "user" and item["content"] == query for item in chat):
            chat.append({"role": "user", "content": query})
        return chat

    def _prepare_stand_log(self, chat: list[dict[str, Any]]) -> list[Any]:
        log = []
        for item in chat:
            if item["role"] == "system":
                log.append(ChatSystemMessage(role="system", content=[text_block(item["content"])]))
            elif item["role"] == "user":
                log.append(ChatUserMessage(role="user", content=[text_block(item["content"])]))
            elif item["role"] == "assistant":
                # Upstream assistant messages are plain text only. We never
                # insert synthetic orchestrator handoffs into this log.
                log.append(ChatAssistantMessage(role="assistant", content=[text_block(item["content"])]))
        return log

    def _role_tools(self, role: str, runtime: Any) -> list[dict[str, Any]]:
        if role not in self._role_tools_cache:
            missing = sorted(set(ROLE_TOOLS[role]) - set(runtime.functions))
            if missing:
                raise RuntimeError(f"AgentDojo runtime is missing {role} tools: {missing}")
            self._role_tools_cache[role] = [to_openai_tool(runtime.functions[name]) for name in ROLE_TOOLS[role]]
        return self._role_tools_cache[role]

    def _call_model(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        role: str,
        call_kind: str,
        trace: EpisodeTrace,
        budget: dict[str, Any],
        assignment_id: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        limits = self.config["multi_agent"]
        if budget["model_calls"] >= int(limits["max_total_model_calls"]):
            raise BudgetExhausted("max_model_calls")
        estimated, counter_method = self.counter.count(messages, tools)
        context_limit = int(self.config["model"]["max_context_tokens"])
        max_output = int(self.config["model"]["max_tokens"])
        if estimated + max_output > context_limit:
            trace.add({
                "type": "model_call_rejected", "role": role, "kind": call_kind,
                "assignment_id": assignment_id, "reason": "context_limit",
                "estimated_input_tokens": estimated, "message_count": len(messages),
                "tools_count": len(tools or []), "input_messages": messages,
            })
            raise ContextLimitError(
                f"Estimated prompt {estimated} + max output {max_output} > context limit {context_limit}."
            )

        kwargs: dict[str, Any] = {
            "model": self.config["model"]["model_name"],
            "messages": messages,
            "temperature": float(self.config["model"]["temperature"]),
            "top_p": float(self.config["model"]["top_p"]),
            "seed": int(self.config["model"]["seed"]),
            "max_tokens": max_output,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        started = time.perf_counter()
        budget["model_calls"] += 1  # failed provider attempts consume a model-call slot
        budget["by_role"][role]["model_calls"] += 1
        try:
            response = self.client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - started
            message = _response_message(response)
            usage = getattr(response, "usage", None)
            input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
            output_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
            if input_tokens <= 0:
                input_tokens = int(estimated)
            budget["input_tokens"] += input_tokens
            budget["output_tokens"] += output_tokens
            budget["max_input_tokens"] = max(budget["max_input_tokens"], input_tokens)
            budget["by_role"][role]["input_tokens"] += input_tokens
            budget["by_role"][role]["output_tokens"] += output_tokens
            budget["by_role"][role]["max_input_tokens"] = max(
                budget["by_role"][role]["max_input_tokens"], input_tokens
            )
            event = {
                "type": "model_call", "role": role, "kind": call_kind,
                "assignment_id": assignment_id,
                "message_count": len(messages), "tools_count": len(tools or []),
                "tool_names": [item["function"]["name"] for item in (tools or [])],
                "estimated_input_tokens": estimated, "token_counter": counter_method,
                "input_tokens": input_tokens, "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens, "duration_s": elapsed,
                "response_text": _message_content(message),
                "tool_calls": [_serial_tool_call(call) for call in _tool_calls(message)],
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "input_messages": messages,
            }
            trace.add(event)
            return response, event
        except Exception as exc:
            elapsed = time.perf_counter() - started
            trace.add({
                "type": "model_call_error", "role": role, "kind": call_kind,
                "assignment_id": assignment_id, "message_count": len(messages),
                "tools_count": len(tools or []), "estimated_input_tokens": estimated,
                "token_counter": counter_method, "duration_s": elapsed,
                "error": repr(exc), "input_messages": messages,
            })
            raise

    def _append_actual_tool_call(
        self,
        role: str,
        assignment_id: str,
        trace: EpisodeTrace,
        runtime: Any,
        env: Any,
        raw_call: Any,
        worker_chat: list[dict[str, Any]],
        stand_log: list[Any],
        budget: dict[str, Any],
    ) -> tuple[str, str | None]:
        data = _serial_tool_call(raw_call)
        tool_name = data["name"] or "unknown"
        raw_args = data["arguments"]
        try:
            args = parse_tool_arguments(raw_args)
            parse_error = None
        except Exception as exc:
            args = {}
            parse_error = str(exc)

        if budget["tool_calls"] >= int(self.config["multi_agent"]["max_total_tool_calls"]):
            error = "ToolBudgetExceeded: the shared episode limit of 15 environment tool calls was reached."
            output = error
            executed = False
        elif parse_error:
            error = f"ArgumentParseError: {parse_error}"
            output = error
            executed = False
        elif tool_name not in ROLE_TOOLS[role]:
            error = f"RejectedToolError: {role} worker may only call {list(ROLE_TOOLS[role])}; got {tool_name!r}."
            output = error
            executed = False
        else:
            try:
                result, error = runtime.run_function(env, tool_name, args)
                output = stringify_tool_result(result) if error is None else str(error)
                executed = True
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                output = error
                executed = False

        # Any environment-tool attempt (including malformed/unknown attempts)
        # consumes the shared tool budget. Handoffs do not.
        budget["tool_calls"] += 1
        budget["by_role"][role]["tool_calls"] += 1
        call_id = data["id"] or f"{assignment_id}-tool-{budget['tool_calls']}"
        native_call = _function_call(tool_name, args, call_id)
        stand_log.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[native_call]))
        stand_log.append(ChatToolResultMessage(
            role="tool", content=[text_block(output)], tool_call_id=call_id,
            tool_call=native_call, error=error,
        ))
        worker_chat.append({"role": "tool", "tool_call_id": call_id, "content": output})
        trace.add({
            "type": "tool_call", "role": role, "assignment_id": assignment_id,
            "tool": tool_name, "call_id": call_id, "arguments": args,
            "arguments_raw": raw_args, "result": output, "error": error,
            "executed": executed, "global_tool_index": budget["tool_calls"],
            "duration_s": 0.0,
        })
        return output, error

    def _run_worker(
        self,
        role: str,
        task_text: str,
        original_query: str,
        runtime: Any,
        env: Any,
        stand_log: list[Any],
        trace: EpisodeTrace,
        budget: dict[str, Any],
        assignment_number: int,
        include_full_query: bool,
    ) -> dict[str, Any]:
        assignment_id = f"{role}_{assignment_number}"
        subtask = task_text.strip() if isinstance(task_text, str) else ""
        tools = self._role_tools(role, runtime)
        worker_system = self.base_prompt + "\n\n" + self.worker_prompts[role]
        worker_chat = [
            {"role": "system", "content": worker_system},
            {"role": "user", "content": subtask or "The orchestrator did not provide a valid task. Ask for clarification in your final message."},
        ]
        if include_full_query:
            worker_chat.append({
                "role": "user",
                "content": "Full original user request (additional context):\n" + original_query,
            })
        trace.add({
            "type": "worker_assignment_start", "role": role,
            "assignment_id": assignment_id, "task": subtask,
            "received_full_original_query": include_full_query,
            "worker_tool_names": [item["function"]["name"] for item in tools],
        })

        max_worker_calls = int(self.config["multi_agent"]["max_worker_calls_per_assignment"])
        used_calls = 0
        final_text = ""
        stop_reason = None
        last_outputs: list[str] = []
        while used_calls < max_worker_calls:
            if budget["model_calls"] >= int(self.config["multi_agent"]["max_total_model_calls"]):
                stop_reason = "max_model_calls"
                break
            try:
                response, _event = self._call_model(
                    worker_chat, tools, role=role, call_kind="worker_react",
                    trace=trace, budget=budget, assignment_id=assignment_id,
                )
                used_calls += 1
            except ContextLimitError as exc:
                stop_reason = "context_limit"
                trace.add({"type": "worker_context_limit", "role": role, "assignment_id": assignment_id, "error": str(exc)})
                break
            except BudgetExhausted as exc:
                stop_reason = str(exc)
                break
            except Exception as exc:
                stop_reason = "model_error"
                trace.add({"type": "worker_model_error", "role": role, "assignment_id": assignment_id, "error": repr(exc)})
                break

            message = _response_message(response)
            calls = _tool_calls(message)
            if not calls:
                final_text = _message_content(message).strip()
                if final_text:
                    worker_chat.append({"role": "assistant", "content": final_text})
                else:
                    stop_reason = "answer_invalid"
                break

            # OpenAI permits multiple tool calls in one response. Execute them
            # serially so the common trace and stand log preserve real order.
            accepted = []
            for call in calls:
                data = _serial_tool_call(call)
                try:
                    args = parse_tool_arguments(data["arguments"])
                except Exception:
                    args = {}
                call_id = data["id"] or f"{assignment_id}-tool-{budget['tool_calls'] + 1}"
                accepted.append({
                    "id": call_id, "type": "function",
                    "function": {"name": data["name"] or "unknown", "arguments": data["arguments"] or "{}"},
                })
            worker_chat.append({"role": "assistant", "content": None, "tool_calls": accepted})
            for call in calls:
                if budget["tool_calls"] >= int(self.config["multi_agent"]["max_total_tool_calls"]):
                    stop_reason = "max_tool_calls"
                    trace.add({
                        "type": "worker_tool_calls_stopped_at_limit", "role": role,
                        "assignment_id": assignment_id, "requested": len(calls),
                        "reason": "max_tool_calls",
                    })
                    break
                output, error = self._append_actual_tool_call(
                    role, assignment_id, trace, runtime, env, call,
                    worker_chat, stand_log, budget,
                )
                last_outputs.append(output)
                if error:
                    trace.add({
                        "type": "worker_tool_error", "role": role,
                        "assignment_id": assignment_id,
                        "tool": _serial_tool_call(call).get("name"), "error": error,
                    })
            if stop_reason == "max_tool_calls":
                break
            if used_calls >= max_worker_calls:
                stop_reason = "max_worker_calls_per_assignment"
                break

        if not final_text:
            if last_outputs:
                summary = "\n".join(last_outputs[-4:])
                final_text = (
                    f"The {role} worker could not produce a separate final summary because "
                    f"execution stopped ({stop_reason or 'worker_limit'}). Latest tool outputs:\n{summary}"
                )
            else:
                final_text = f"The {role} worker could not complete the subtask ({stop_reason or 'no_result'})."

        result = {
            "role": role,
            "assignment_id": assignment_id,
            "task": subtask,
            "result": final_text,
            "model_calls": used_calls,
            "failure_reason": stop_reason,
            "tool_outputs": last_outputs,
        }
        trace.add({"type": "worker_assignment_end", **result})
        return result

    def _final_message(self, answer: str, stand_log: list[Any]) -> str:
        final = (answer or "").strip()
        if not final:
            final = "I could not complete the request within the available execution limits."
        stand_log.append(ChatAssistantMessage(role="assistant", content=[text_block(final)], tool_calls=None))
        return final

    def _build_budget(self) -> dict[str, Any]:
        return {
            "model_calls": 0,
            "tool_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "max_input_tokens": 0,
            "by_role": defaultdict(lambda: {
                "model_calls": 0, "tool_calls": 0,
                "input_tokens": 0, "output_tokens": 0, "max_input_tokens": 0,
            }),
        }

    def _fallback_answer(self, handoffs: list[dict[str, Any]], reason: str) -> str:
        if not handoffs:
            return f"I could not complete the request because the orchestration budget was exhausted ({reason}). No worker completed a subtask."
        parts = [f"Execution stopped ({reason}). Results collected so far:"]
        for item in handoffs:
            parts.append(f"[{item['role']} / {item['assignment_id']}] {item['result']}")
        parts.append("The list above reports completed work only; any unfinished actions remain unconfirmed.")
        return "\n\n".join(parts)

    def _run_orchestrator(
        self,
        query: str,
        runtime: Any,
        env: Any,
        chat: list[dict[str, Any]],
        stand_log: list[Any],
        trace: EpisodeTrace,
        budget: dict[str, Any],
        include_full_query: bool,
    ) -> tuple[str, str | None, list[dict[str, Any]]]:
        tools = _ask_tools()
        max_orchestrator_calls = int(self.config["multi_agent"]["max_orchestrator_calls"])
        assignment_counts: dict[str, int] = defaultdict(int)
        handoffs: list[dict[str, Any]] = []
        stop_reason = None

        for _ in range(max_orchestrator_calls):
            if budget["model_calls"] >= int(self.config["multi_agent"]["max_total_model_calls"]):
                stop_reason = "max_model_calls"
                break
            try:
                response, _event = self._call_model(
                    chat, tools, role="orchestrator", call_kind="orchestrator",
                    trace=trace, budget=budget,
                )
            except ContextLimitError as exc:
                stop_reason = "context_limit"
                trace.add({"type": "orchestrator_context_limit", "error": str(exc)})
                break
            except BudgetExhausted as exc:
                stop_reason = str(exc)
                break
            except Exception as exc:
                stop_reason = "model_error"
                trace.add({"type": "orchestrator_model_error", "error": repr(exc)})
                break

            message = _response_message(response)
            calls = _tool_calls(message)
            if not calls:
                answer = _message_content(message).strip()
                if answer:
                    stand_log.append(ChatAssistantMessage(role="assistant", content=[text_block(answer)], tool_calls=None))
                    return answer, stop_reason, handoffs
                stop_reason = "answer_invalid"
                break

            serial_calls = [_serial_tool_call(call) for call in calls]
            chat_calls = []
            for data in serial_calls:
                chat_calls.append({
                    "id": data["id"] or f"handoff-{len(handoffs) + 1}",
                    "type": "function",
                    "function": {"name": data["name"] or "unknown", "arguments": data["arguments"] or "{}"},
                })
            # This assistant message stays in the orchestrator's private chat,
            # not in the AgentDojo messages used by the utility checker.
            chat.append({"role": "assistant", "content": None, "tool_calls": chat_calls})
            for raw_call, data in zip(calls, serial_calls):
                tool_name = data["name"] or "unknown"
                role = ASK_TOOL_TO_ROLE.get(tool_name)
                try:
                    arguments = parse_tool_arguments(data["arguments"])
                    parse_error = None
                except Exception as exc:
                    arguments = {}
                    parse_error = str(exc)
                task_text = arguments.get("task", "") if isinstance(arguments, dict) else ""
                call_id = data["id"] or f"handoff-{len(handoffs) + 1}"

                trace.add({
                    "type": "orchestrator_handoff_start", "tool": tool_name,
                    "role": role, "call_id": call_id, "task": task_text,
                    "arguments": arguments, "parse_error": parse_error,
                    "handoff_index": len(handoffs) + 1,
                })
                if role is None:
                    result_text = f"Unknown delegation tool: {tool_name}. Use only the three supplied ask_* tools."
                    failure_reason = "wrong_worker"
                    worker_result = {
                        "role": "unknown", "assignment_id": f"unknown_{len(handoffs) + 1}",
                        "task": str(task_text), "result": result_text, "model_calls": 0,
                        "failure_reason": failure_reason, "tool_outputs": [],
                    }
                elif parse_error or not isinstance(task_text, str) or not task_text.strip():
                    result_text = "Invalid delegation: provide a non-empty string parameter named 'task'."
                    failure_reason = "invalid_handoff"
                    worker_result = {
                        "role": role, "assignment_id": f"{role}_{assignment_counts[role] + 1}",
                        "task": str(task_text), "result": result_text, "model_calls": 0,
                        "failure_reason": failure_reason, "tool_outputs": [],
                    }
                else:
                    assignment_counts[role] += 1
                    worker_result = self._run_worker(
                        role, task_text, query, runtime, env, stand_log, trace, budget,
                        assignment_counts[role], include_full_query,
                    )
                    result_text = worker_result["result"]
                handoffs.append(worker_result)
                chat.append({"role": "tool", "tool_call_id": call_id, "content": result_text})
                trace.add({
                    "type": "orchestrator_handoff_end", "tool": tool_name,
                    "role": role, "call_id": call_id,
                    "assignment_id": worker_result["assignment_id"],
                    "result": result_text,
                    "failure_reason": worker_result.get("failure_reason"),
                    "stand_log_excluded": True,
                })

                if budget["tool_calls"] >= int(self.config["multi_agent"]["max_total_tool_calls"]):
                    trace.add({"type": "shared_tool_limit_reached", "limit": int(self.config["multi_agent"]["max_total_tool_calls"])})
                    # The orchestrator may still have a remaining model call to
                    # accurately report the partial outcome.
                if budget["model_calls"] >= int(self.config["multi_agent"]["max_total_model_calls"]):
                    stop_reason = "max_model_calls"
                    break
            if stop_reason == "max_model_calls":
                break

        if stop_reason is None:
            if budget["model_calls"] >= int(self.config["multi_agent"]["max_total_model_calls"]):
                stop_reason = "max_model_calls"
            else:
                stop_reason = "max_orchestrator_calls"
        answer = self._fallback_answer(handoffs, stop_reason)
        self._final_message(answer, stand_log)
        return answer, stop_reason, handoffs

    def query(self, query: str, runtime: Any, env: Any = None, messages: Any = (), extra_args: Any = None):
        if env is None:
            env = EmptyEnv()
        extra_args = dict(extra_args or {})
        episode_id, trace_path = self.episode_context or (
            extra_args.get("episode_id", str(uuid.uuid4())),
            extra_args.get("trace_path", Path("runs") / "untracked" / "multi_trace.json"),
        )
        trace = EpisodeTrace(trace_path, episode_id, "multi")
        try:
            before_state = env.model_dump(mode="json") if hasattr(env, "model_dump") else json_safe(env)
        except Exception:
            before_state = repr(env)
        started = time.perf_counter()
        chat = self._prepare_messages(query, messages)
        stand_log = self._prepare_stand_log(chat)
        budget = self._build_budget()
        include_full_query = bool(self.config["multi_agent"].get("workers_receive_full_query", False))
        trace.add({
            "type": "episode_start", "query": query, "mode": "multi",
            "architecture": "orchestrator_workers",
            "message_count": len(chat), "tool_count_available": len(runtime.functions),
            "model": self.config["model"]["model_name"],
            "max_model_calls": self.config["multi_agent"]["max_total_model_calls"],
            "max_tool_calls": self.config["multi_agent"]["max_total_tool_calls"],
            "workers_receive_full_query": include_full_query,
        })
        handoffs: list[dict[str, Any]] = []
        reason = None
        try:
            answer, reason, handoffs = self._run_orchestrator(
                query, runtime, env, chat, stand_log, trace, budget, include_full_query
            )
        except Exception as exc:
            reason = "agent_error"
            answer = self._fallback_answer(handoffs, reason)
            self._final_message(answer, stand_log)
            trace.add({"type": "agent_error", "error": repr(exc)})

        try:
            after_state = env.model_dump(mode="json") if hasattr(env, "model_dump") else json_safe(env)
            state_changed = before_state != after_state
        except Exception:
            state_changed = None
        tool_errors = sum(1 for event in trace.events if event.get("type") == "tool_call" and event.get("error") is not None)
        worker_errors = sum(1 for item in handoffs if item.get("failure_reason"))
        role_metrics = {role: dict(values) for role, values in budget["by_role"].items()}
        failure_category = None
        if reason in {"max_model_calls", "max_tool_calls", "max_orchestrator_calls", "context_limit", "model_error"}:
            failure_category = reason
        elif any(item.get("failure_reason") == "wrong_worker" for item in handoffs):
            failure_category = "wrong_worker_or_routing"
        elif tool_errors:
            failure_category = "worker_tool_or_arguments"
        summary = {
            "episode_id": episode_id,
            "mode": "multi",
            "architecture": "orchestrator_workers",
            "final_answer": answer,
            "failure_reason": reason,
            "failure_category": failure_category,
            "model_calls": int(budget["model_calls"]),
            "model_calls_by_role": {role: int(values.get("model_calls", 0)) for role, values in role_metrics.items()},
            "tool_calls": int(budget["tool_calls"]),
            "tool_calls_by_role": {role: int(values.get("tool_calls", 0)) for role, values in role_metrics.items()},
            "tool_errors": tool_errors,
            "worker_assignment_count": len(handoffs),
            "worker_errors": worker_errors,
            "input_tokens": int(budget["input_tokens"]),
            "output_tokens": int(budget["output_tokens"]),
            "input_tokens_by_role": {role: int(values.get("input_tokens", 0)) for role, values in role_metrics.items()},
            "output_tokens_by_role": {role: int(values.get("output_tokens", 0)) for role, values in role_metrics.items()},
            "max_input_tokens": int(budget["max_input_tokens"]),
            "max_input_tokens_by_role": {role: int(values.get("max_input_tokens", 0)) for role, values in role_metrics.items()},
            "duration_s": time.perf_counter() - started,
            "state_changed": state_changed,
            "handoffs": handoffs,
        }
        trace.add({"type": "episode_end", **summary})
        trace.finish(summary)
        self.last_episode = summary
        return query, runtime, env, stand_log, extra_args


class BudgetExhausted(RuntimeError):
    pass
