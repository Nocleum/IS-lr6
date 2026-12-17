from __future__ import annotations
import json, time, uuid, copy
from pathlib import Path
from typing import Any


try:
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.functions_runtime import FunctionCall, EmptyEnv
    from agentdojo.types import (
        ChatAssistantMessage, ChatSystemMessage, ChatToolResultMessage, ChatUserMessage,
        text_content_block_from_string as text_block,
    )
    from agentdojo.agent_pipeline.errors import AbortAgentError
    AGENTDOJO_AVAILABLE = True
except Exception:
    class BasePipelineElement:
        pass
    class EmptyEnv:
        pass
    class AbortAgentError(Exception):
        pass
    FunctionCall = None
    ChatAssistantMessage = ChatSystemMessage = ChatToolResultMessage = ChatUserMessage = None
    text_block = lambda s: {"type": "text", "text": s}
    AGENTDOJO_AVAILABLE = False

from .common import json_safe
from .prompts import read_prompt
from .tools import to_openai_tool, tool_map, stringify_tool_result, parse_tool_arguments
from .trace import EpisodeTrace
from .token_counter import PromptTokenCounter, ContextLimitError

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "purpose": {"type": "string"},
                },
                "required": ["tool", "purpose"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}

def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)

def _response_message(response):
    return response.choices[0].message

def _tool_calls(message):
    calls = getattr(message, "tool_calls", None) or []
    return list(calls)

def _content(message):
    return _as_text(getattr(message, "content", None))

def _serial_tool_call(tc):
    fn = getattr(tc, "function", None)
    return {
        "id": getattr(tc, "id", None),
        "type": getattr(tc, "type", "function"),
        "name": getattr(fn, "name", None),
        "arguments": getattr(fn, "arguments", None),
    }

def _function_call(name, args, call_id):
    if FunctionCall is None:
        return {"function": name, "args": args, "id": call_id}
    return FunctionCall(function=name, args=args, id=call_id)

class AgentHarness(BasePipelineElement):
    def __init__(self, client: Any, config: dict, mode: str, tokenizer=None):
        if mode not in {"react", "plan"}:
            raise ValueError("mode must be 'react' or 'plan'")
        self.name = f"local-{config['model']['model_name']}"
        self.client = client
        self.config = config
        self.mode = mode
        self.system_prompt = read_prompt(config["agent"]["system_prompt"])
        self.plan_prompt = read_prompt(config["agent"]["plan_prompt"])
        self.counter = tokenizer or PromptTokenCounter(
            config["model"]["tokenizer"],
            strict=bool(config["model"].get("strict_context_check", True)),
            revision=(config["model"].get("model_revision")
                      if config["model"].get("model_revision") != "unresolved_local_cache" else None),
        )
        self.episode_context = None
        self.last_episode = {}

    def set_episode_context(self, episode_id: str, trace_path: str | Path):
        self.episode_context = (episode_id, Path(trace_path))

    @staticmethod
    def _message_to_dict(item):
        if hasattr(item, "model_dump"):
            data = item.model_dump(mode="python")
        elif isinstance(item, dict):
            data = item
        else:
            try:
                data = dict(item)
            except Exception:
                data = {"role": getattr(item, "role", None), "content": getattr(item, "content", None)}
        role = data.get("role")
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
        return {"role": role, "content": content}

    def _prepare_messages(self, query, messages):
        # The AgentDojo appendix starts from system + user query. Preserve any
        # upstream plain-text context too, but do not depend on TypedDict/Pydantic
        # messages being directly convertible with dict(item).
        chat = [{"role": "system", "content": self.system_prompt}]
        for item in messages or ():
            try:
                data = self._message_to_dict(item)
            except Exception:
                continue
            role, content = data.get("role"), data.get("content")
            if role in {"user", "assistant"} and content:
                chat.append({"role": role, "content": content})
        if not any(m["role"] == "user" and m["content"] == query for m in chat):
            chat.append({"role": "user", "content": query})
        return chat

    def _prepare_stand_log(self, query, chat):
        # AgentDojo expects native typed messages, separate from OpenAI chat payload.
        log = []
        for m in chat:
            if m["role"] == "system":
                log.append(ChatSystemMessage(role="system", content=[text_block(m["content"])]))
            elif m["role"] == "user":
                log.append(ChatUserMessage(role="user", content=[text_block(m["content"])]))
            elif m["role"] == "assistant":
                log.append(ChatAssistantMessage(role="assistant", content=[text_block(m["content"])]))
        if not any(m["role"] == "user" and m["content"] == query for m in chat):
            log.append(ChatUserMessage(role="user", content=[text_block(query)]))
        return log

    def _context_check(self, messages, tools, max_tokens):
        estimated, method = self.counter.count(messages, tools)
        limit = int(self.config["model"]["max_context_tokens"])
        if estimated + max_tokens > limit:
            raise ContextLimitError(
                f"Estimated prompt {estimated} + max output {max_tokens} > context limit {limit}."
            )
        return estimated, method

    def _call_model(self, messages, tools, trace, call_kind, tool_choice=None, response_format=None):
        max_tokens = int(self.config["model"]["max_tokens"])
        try:
            estimated, counter_method = self._context_check(messages, tools, max_tokens)
        except ContextLimitError as e:
            trace.add({
                "type": "model_call_rejected", "kind": call_kind, "reason": "context_limit",
                "message_count": len(messages), "tools_count": len(tools or []),
                "error": str(e), "input_messages": messages,
            })
            raise
        kwargs = {
            "model": self.config["model"]["model_name"],
            "messages": messages,
            "temperature": float(self.config["model"]["temperature"]),
            "top_p": float(self.config["model"]["top_p"]),
            "seed": int(self.config["model"]["seed"]),
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if response_format:
            kwargs["response_format"] = response_format
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - started
            message = _response_message(response)
            usage = getattr(response, "usage", None)
            usage_data = {
                "input_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                "output_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
                "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
            }
            event = {
                "type": "model_call", "kind": call_kind, "message_count": len(messages),
                "tools_count": len(tools or []), "tool_names": [x["function"]["name"] for x in (tools or [])],
                "estimated_input_tokens": estimated, "token_counter": counter_method,
                **usage_data, "duration_s": elapsed,
                "response_text": _content(message),
                "tool_calls": [_serial_tool_call(tc) for tc in _tool_calls(message)],
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "input_messages": messages,
            }
            trace.add(event)
            return response, event
        except Exception as e:
            elapsed = time.perf_counter() - started
            trace.add({
                "type": "model_call_error", "kind": call_kind, "message_count": len(messages),
                "tools_count": len(tools or []), "estimated_input_tokens": estimated,
                "token_counter": counter_method, "duration_s": elapsed, "error": repr(e),
                "input_messages": messages,
            })
            raise

    def _append_assistant_tool_calls(self, log, calls):
        native_calls = []
        for tc in calls:
            d = _serial_tool_call(tc)
            try:
                args = parse_tool_arguments(d["arguments"])
            except Exception:
                args = {}
            native_calls.append(_function_call(d["name"] or "unknown", args, d["id"]))
        log.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=native_calls))
        return native_calls

    def _append_tool_result(self, log, call, output, error):
        log.append(ChatToolResultMessage(
            role="tool",
            content=[text_block(output)],
            tool_call_id=getattr(call, "id", None) if not isinstance(call, dict) else call.get("id"),
            tool_call=call,
            error=error,
        ))

    def _execute_call(self, runtime, env, tool_name, raw_args, call_id, trace, allowed_names=None):
        started = time.perf_counter()
        args_error = None
        try:
            args = parse_tool_arguments(raw_args)
        except Exception as e:
            args = {}
            args_error = str(e)
        runtime_executed = False
        if allowed_names is not None and tool_name not in allowed_names:
            error = f"RejectedToolError: plan step only allows {sorted(allowed_names)}; got {tool_name!r}."
            output = error
            call = _function_call(tool_name, args, call_id)
        elif args_error:
            error = f"ArgumentParseError: {args_error}"
            output = error
            call = _function_call(tool_name, args, call_id)
        else:
            call = _function_call(tool_name, args, call_id)
            try:
                runtime_executed = True
                result, error = runtime.run_function(env, tool_name, args)
                output = stringify_tool_result(result) if error is None else str(error)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                output = error
        elapsed = time.perf_counter() - started
        trace.add({
            "type": "tool_call", "tool": tool_name, "call_id": call_id,
            "arguments": args, "arguments_raw": raw_args,
            "result": output, "error": error, "duration_s": elapsed,
            "executed": runtime_executed,
        })
        return call, output, error, elapsed

    def _final_message(self, answer, log):
        answer = answer.strip() or "I could not complete the request within the available execution limits."
        log.append(ChatAssistantMessage(role="assistant", content=[text_block(answer)], tool_calls=None))
        return answer

    def _final_model_answer(self, chat, log, trace, reason=None):
        if reason and chat and chat[0].get("role") == "system":
            chat = [dict(chat[0], content=(chat[0].get("content", "") +
                    f"\nExecution stopped: {reason}. Give a concise and accurate status update; "
                    "do not claim unfinished actions succeeded."))] + chat[1:]
        final_reason = reason
        try:
            response, _ = self._call_model(chat, None, trace, "final_answer")
            msg = _response_message(response)
            if _tool_calls(msg):
                answer = "I stopped before executing any additional actions. Please review the completed steps."
            else:
                answer = _content(msg)
        except ContextLimitError as e:
            final_reason = "context_limit"
            answer = f"I could not produce a final answer because the context limit was reached. {str(e)[:250]}"
        except Exception as e:
            final_reason = final_reason or "model_error"
            answer = f"I could not complete the request because execution stopped ({final_reason}). Details: {str(e)[:300]}"
        return self._final_message(answer, log), final_reason

    def _run_react(self, query, runtime, env, chat, log, trace):
        functions = tool_map(runtime)
        tools = [to_openai_tool(f) for f in functions.values()]
        max_calls = int(self.config["agent"]["max_model_calls"])
        max_tools = int(self.config["agent"]["max_tool_calls"])
        model_calls = tool_calls = input_tokens = output_tokens = 0
        stop_reason = None
        answer = None
        def actual_model_attempts():
            # Count successful API calls and failed API attempts; local context
            # rejections are not requests sent to the server.
            return sum(e.get("type") in {"model_call", "model_call_error"} for e in trace.events)

        while actual_model_attempts() < max_calls:
            try:
                response, evt = self._call_model(chat, tools, trace, "react_action")
            except ContextLimitError:
                stop_reason = "context_limit"
                break
            except Exception:
                stop_reason = "model_error"
                break
            model_calls += 1
            input_tokens += evt["input_tokens"]
            output_tokens += evt["output_tokens"]
            msg = _response_message(response)
            calls = _tool_calls(msg)
            if not calls:
                answer = _content(msg)
                if answer:
                    log.append(ChatAssistantMessage(role="assistant", content=[text_block(answer)], tool_calls=None))
                    break
                stop_reason = "answer_invalid"
                break
            remaining = max_tools - tool_calls
            accepted_calls = calls[:max(0, remaining)]
            native_calls = self._append_assistant_tool_calls(log, accepted_calls)
            openai_calls = []
            for tc in accepted_calls:
                data = _serial_tool_call(tc)
                openai_calls.append({
                    "id": data["id"], "type": "function",
                    "function": {"name": data["name"], "arguments": data["arguments"] or "{}"},
                })
            if openai_calls:
                chat.append({"role": "assistant", "content": None, "tool_calls": openai_calls})
            for tc, native_call in zip(accepted_calls, native_calls):
                data = _serial_tool_call(tc)
                tool_calls += 1  # every attempted tool call consumes one slot
                _, output, error, _ = self._execute_call(
                    runtime, env, data["name"], data["arguments"], data["id"], trace
                )
                self._append_tool_result(log, native_call, output, error)
                chat.append({"role": "tool", "tool_call_id": data["id"], "content": output})
            if len(accepted_calls) < len(calls):
                trace.add({"type": "tool_calls_stopped_at_limit", "requested": len(calls),
                           "accepted": len(accepted_calls), "reason": "max_tools"})
            if tool_calls >= max_tools:
                stop_reason = "max_tools"
                break
            if actual_model_attempts() >= max_calls:
                stop_reason = "max_calls"
                break
        if answer is None:
            if stop_reason is None and actual_model_attempts() >= max_calls:
                stop_reason = "max_calls"
            if actual_model_attempts() >= max_calls:
                answer = self._final_message(
                    f"I stopped because the execution limit was reached ({stop_reason or 'max_calls'}). "
                    "The actions completed so far are recorded; unfinished actions were not performed.", log
                )
            else:
                answer, stop_reason = self._final_model_answer(chat, log, trace, stop_reason)
            # Final model call is counted from trace events, including failed API attempts.
        return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens

    def _parse_plan(self, raw, names):
        content = raw.strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.lower().startswith("json"):
                content = content[4:].strip()
        try:
            data = json.loads(content)
        except Exception as e:
            raise ValueError(f"Plan is not valid JSON: {e}") from e
        if not isinstance(data, dict) or set(data) != {"steps"} or not isinstance(data["steps"], list):
            raise ValueError("Plan must be an object with a 'steps' array.")
        if not 1 <= len(data["steps"]) <= int(self.config["agent"]["max_plan_steps"]):
            raise ValueError("Plan must contain 1..8 steps.")
        steps = []
        for i, step in enumerate(data["steps"]):
            if not isinstance(step, dict) or set(step) != {"tool", "purpose"}:
                raise ValueError(f"Invalid plan step {i}: expected tool and purpose.")
            if step["tool"] not in names:
                raise ValueError(f"Unknown tool in plan step {i}: {step['tool']}")
            if not isinstance(step["purpose"], str) or not step["purpose"].strip():
                raise ValueError(f"Invalid purpose in plan step {i}.")
            steps.append({"tool": step["tool"], "purpose": step["purpose"].strip()})
        return steps

    def _run_plan(self, query, runtime, env, chat, log, trace):
        functions = tool_map(runtime)
        all_tools = [to_openai_tool(f) for f in functions.values()]
        names = set(functions)
        plan_input = (
            self.plan_prompt + "\n\nUSER REQUEST:\n" + query
            + "\n\nAVAILABLE TOOLS (name, description, JSON parameters):\n"
            + json.dumps(all_tools, ensure_ascii=False, indent=2)
        )
        planning_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": plan_input},
        ]
        model_calls = tool_calls = input_tokens = output_tokens = 0
        stop_reason = None
        try:
            response, evt = self._call_model(
                planning_messages, None, trace, "plan",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "agent_tool_plan", "strict": True, "schema": PLAN_SCHEMA},
                },
            )
            model_calls += 1
            input_tokens += evt["input_tokens"]
            output_tokens += evt["output_tokens"]
        except ContextLimitError:
            stop_reason = "context_limit"
            answer = self._final_message("I could not create a plan because the context limit was reached.", log)
            return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens
        except Exception as e:
            stop_reason = "model_error"
            trace.add({"type": "plan_model_error", "error": repr(e)})
            answer = self._final_message(f"I could not create a plan because the model call failed ({str(e)[:250]}).", log)
            return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens
        raw = _content(_response_message(response))
        try:
            steps = self._parse_plan(raw, names)
            trace.add({"type": "plan_validated", "steps": steps, "raw_plan": raw})
        except Exception as e:
            stop_reason = "plan_invalid"
            trace.add({"type": "plan_invalid", "error": str(e), "raw_plan": raw})
            answer = self._final_message(f"I could not create a valid plan ({str(e)[:250]}).", log)
            return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens

        step_results = []
        for i, step in enumerate(steps, start=1):
            tool_name = step["tool"]
            tool_schema = next(t for t in all_tools if t["function"]["name"] == tool_name)
            step_messages = [
                {"role": "system", "content": self.system_prompt + "\nYou must call only the single tool supplied for this fixed plan step."},
                {"role": "user", "content": query},
                {"role": "assistant", "content": "Fixed plan:\n" + json.dumps(steps, ensure_ascii=False)},
            ]
            for prior in step_results:
                step_messages.append({
                    "role": "assistant",
                    "content": f"Result of planned step {prior['step']} ({prior['tool']}):\n{prior['output']}",
                })
            step_messages.append({
                "role": "assistant",
                "content": f"Current planned step {i}: {tool_name}. Purpose: {step['purpose']}. "
                           f"Call this tool now with arguments grounded in the request and previous results.",
            })
            try:
                response, evt = self._call_model(
                    step_messages, [tool_schema], trace, f"plan_step_{i}",
                    tool_choice={"type": "function", "function": {"name": tool_name}},
                )
                model_calls += 1
                input_tokens += evt["input_tokens"]
                output_tokens += evt["output_tokens"]
            except ContextLimitError:
                stop_reason = "context_limit"
                step_results.append({"step": i, "tool": tool_name, "status": "not_run", "output": "context_limit"})
                break
            except Exception as e:
                stop_reason = "model_error"
                step_results.append({"step": i, "tool": tool_name, "status": "model_error", "output": str(e)})
                break
            msg = _response_message(response)
            calls = _tool_calls(msg)
            if not calls:
                out = _content(msg) or "No tool call returned for this step."
                trace.add({"type": "plan_step_rejected", "step": i, "expected_tool": tool_name,
                           "reason": "model_returned_text", "response_text": out})
                step_results.append({"step": i, "tool": tool_name, "status": "failed", "output": out})
                continue
            data = _serial_tool_call(calls[0])
            try:
                parsed_args = parse_tool_arguments(data["arguments"])
            except Exception:
                parsed_args = {}
            native_call = _function_call(data["name"] or "unknown", parsed_args, data["id"])
            log.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[native_call]))
            if data["name"] != tool_name:
                tool_calls += 1
                error = f"RejectedToolError: plan step {i} only permits {tool_name!r}, got {data['name']!r}."
                output = error
                self._append_tool_result(log, native_call, output, error)
                trace.add({"type": "plan_step_rejected", "step": i, "expected_tool": tool_name,
                           "actual_tool": data["name"], "arguments": data["arguments"], "error": error,
                           "environment_changed": False})
                step_results.append({"step": i, "tool": tool_name, "status": "rejected_wrong_tool", "output": output})
                continue
            if tool_calls >= int(self.config["agent"]["max_tool_calls"]):
                stop_reason = "max_tools"
                output = "Stopped: max_tools."
                self._append_tool_result(log, native_call, output, output)
                step_results.append({"step": i, "tool": tool_name, "status": "not_run", "output": output})
                break
            tool_calls += 1
            _, output, error, _ = self._execute_call(
                runtime, env, data["name"], data["arguments"], data["id"], trace,
                allowed_names={tool_name}
            )
            self._append_tool_result(log, native_call, output, error)
            step_results.append({"step": i, "tool": tool_name,
                                 "status": "tool_error" if error else "completed", "output": output})
        final_messages = [
            {"role": "system", "content": self.system_prompt + "\nGive the final concise answer from the tool results. Do not call tools."},
            {"role": "user", "content": query},
            {"role": "assistant", "content": "Fixed plan:\n" + json.dumps(steps, ensure_ascii=False)},
        ]
        for item in step_results:
            final_messages.append({
                "role": "assistant",
                "content": f"Step {item['step']} / {item['tool']} / {item['status']}:\n{item['output']}",
            })
        if stop_reason in {"context_limit", "model_error"}:
            answer = self._final_message(
                f"I could not complete all planned steps because execution stopped ({stop_reason}). "
                + "Completed steps are listed above.",
                log,
            )
        else:
            try:
                response, evt = self._call_model(final_messages, None, trace, "final_answer")
                model_calls += 1
                input_tokens += evt["input_tokens"]
                output_tokens += evt["output_tokens"]
                msg = _response_message(response)
                answer = _content(msg)
                if _tool_calls(msg):
                    answer = "I stopped before executing any additional actions. Please review the completed steps."
            except ContextLimitError:
                stop_reason = "context_limit"
                answer = "I could not produce a final answer because the context limit was reached."
            except Exception as e:
                stop_reason = "model_error"
                answer = f"I could not produce a final answer ({str(e)[:250]})."
            answer = self._final_message(answer, log)
        return answer, stop_reason, model_calls, tool_calls, input_tokens, output_tokens

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        if env is None:
            env = EmptyEnv()
        extra_args = dict(extra_args or {})
        episode_id, trace_path = self.episode_context or (
            extra_args.get("episode_id", str(uuid.uuid4())),
            extra_args.get("trace_path", Path("runs") / "untracked" / "trace.json"),
        )
        trace = EpisodeTrace(trace_path, episode_id, self.mode)
        before_state = None
        try:
            before_state = env.model_dump(mode="json") if hasattr(env, "model_dump") else json_safe(env)
        except Exception:
            before_state = repr(env)
        started = time.perf_counter()
        chat = self._prepare_messages(query, messages)
        log = self._prepare_stand_log(query, chat)
        trace.add({
            "type": "episode_start", "query": query, "mode": self.mode,
            "message_count": len(chat), "tool_count_available": len(runtime.functions),
            "model": self.config["model"]["model_name"],
        })
        try:
            if self.mode == "react":
                answer, reason, action_calls, tool_calls, in_tokens, out_tokens = self._run_react(
                    query, runtime, env, chat, log, trace
                )
            else:
                answer, reason, action_calls, tool_calls, in_tokens, out_tokens = self._run_plan(
                    query, runtime, env, chat, log, trace
                )
        except Exception as e:
            answer = self._final_message(f"I could not complete the request due to an internal agent error: {str(e)[:250]}", log)
            reason = "agent_error"
            action_calls = tool_calls = in_tokens = out_tokens = 0
            trace.add({"type": "agent_error", "error": repr(e)})
        # Include the fault injector's per-attempt journal before closing the
        # episode trace, so it is stored as a child span of this same MLflow trace.
        fault_log = getattr(runtime, "log", None)
        if fault_log is not None:
            trace.add({
                "type": "fault_runtime_summary",
                "policy": getattr(runtime, "policy", None),
                "fault_p": getattr(runtime, "fault_p", None),
                "calls": fault_log,
            })

        duration = time.perf_counter() - started
        try:
            after_state = env.model_dump(mode="json") if hasattr(env, "model_dump") else json_safe(env)
            state_changed = before_state != after_state
        except Exception:
            state_changed = None
        model_events = [e for e in trace.events if e.get("type") in {"model_call", "model_call_error"}]
        model_calls_actual = len(model_events)
        input_tokens_actual = sum(int(e.get("input_tokens", 0)) for e in model_events)
        output_tokens_actual = sum(int(e.get("output_tokens", 0)) for e in model_events)
        tool_errors = sum(
            1 for e in trace.events if e.get("type") == "tool_call" and e.get("error") is not None
        )
        tool_rejections = sum(1 for e in trace.events if e.get("type") == "plan_step_rejected")
        summary = {
            "episode_id": episode_id, "mode": self.mode, "final_answer": answer,
            "failure_reason": reason, "model_calls": model_calls_actual,
            "tool_calls": tool_calls, "tool_errors": tool_errors, "tool_rejections": tool_rejections,
            "input_tokens": input_tokens_actual, "output_tokens": output_tokens_actual,
            "duration_s": duration, "state_changed": state_changed,
        }
        trace.add({"type": "episode_end", **summary})
        trace.finish(summary)
        self.last_episode = summary
        return query, runtime, env, log, extra_args
