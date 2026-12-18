#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild AgentDojo LR4/LR5/LR6 episode traces in MLflow for one selected run.

The utility reads finished local JSON/JSONL traces or trace artifacts already
stored in an MLflow run. It does NOT run AgentDojo, call a model, change run
metrics/params, or delete existing traces. Reconstructed traces are linked to
the selected MLflow run via MlflowClient.start_trace(run_id=...).

Examples
--------
# LR4: traces and results were uploaded to the selected MLflow run
python migrate_mlflow_traces.py --mode lr4 --run-id <MLFLOW_RUN_ID>

# LR6: same, with Assignment spans nested under ask_*_agent delegation spans
python migrate_mlflow_traces.py --mode lr6 --run-id <MLFLOW_RUN_ID>

# LR5: this project version uploads results but may not upload raw trace files;
# point to the exact local run directory to provide traces/results.
python migrate_mlflow_traces.py --mode lr5 --run-id <MLFLOW_RUN_ID> \
    --source-dir runs/lr5_20261217T165956_e37603

# Preview before creating anything in MLflow
python migrate_mlflow_traces.py --mode lr6 --run-id <MLFLOW_RUN_ID> \
    --source-dir runs/lr6_20261217T154318_49aa14 --dry-run

# Use a non-default Tracking Server
python migrate_mlflow_traces.py --mode lr4 --run-id <ID> \
    --tracking-uri http://127.0.0.1:5000

Requirements
------------
Python 3.10+ and MLflow whose MlflowClient exposes start_trace(..., run_id=...),
start_span(), end_span(), and end_trace(). Use a recent MLflow 3.x release.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

LOGGER = logging.getLogger("migrate_mlflow_traces")
TRACE_EVENT_TYPES = {
    "episode_trace_start", "episode_trace_resume", "episode_start", "episode_end",
    "model_call", "model_call_error", "model_call_rejected", "tool_call",
    "tool_error", "tool_rejection", "fault_runtime_summary",
    "orchestrator_handoff_start", "orchestrator_handoff_end",
    "worker_assignment_start", "worker_assignment_end", "worker_tool_error",
}


# ---------------------------------------------------------------------------
# JSON, timestamps, paths
# ---------------------------------------------------------------------------

def json_safe(value: Any, max_chars: int = 16000) -> Any:
    """Produce a JSON serializable value and bound unexpectedly large strings."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) > max_chars:
            return value[:max_chars] + f"… [truncated; original_length={len(value)}]"
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v, max_chars=max_chars) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v, max_chars=max_chars) for v in value]
    try:
        return json_safe(vars(value), max_chars=max_chars)
    except Exception:
        return str(value)[:max_chars]


def as_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    try:
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(value)


def attr_safe(value: Any, max_chars: int = 8000) -> Any:
    """MLflow span attributes are kept scalar; nested objects become JSON strings."""
    if value is None:
        return None
    if isinstance(value, (str, bool, int, float)):
        if isinstance(value, str) and len(value) > max_chars:
            return value[:max_chars] + "…"
        return value
    return as_text(value)[:max_chars]


def clean_attributes(values: dict[str, Any]) -> dict[str, Any]:
    return {str(k): attr_safe(v) for k, v in values.items() if v is not None}


def parse_timestamp_ns(value: Any) -> Optional[int]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1_000_000_000)
    except (TypeError, ValueError, OverflowError):
        return None


def event_times(event: dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    """The journal timestamps model/tool events at completion, so subtract duration."""
    end_ns = parse_timestamp_ns(event.get("timestamp"))
    if end_ns is None:
        return None, None
    duration = event.get("duration_s")
    try:
        duration_ns = max(0, int(float(duration) * 1_000_000_000)) if duration is not None else 0
    except (TypeError, ValueError):
        duration_ns = 0
    # Keep zero-duration calls representable as a non-empty span.
    start_ns = end_ns - max(1, duration_ns)
    return start_ns, end_ns


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                LOGGER.warning("Invalid JSONL %s:%d: %s", path, line_no, exc)
                continue
            if isinstance(item, dict):
                rows.append(item)
    return rows


def load_trace_events(path: Path) -> list[dict[str, Any]]:
    """Read event JSONL or the paired JSON object containing an `events` array."""
    # Prefer JSONL: it is the append-only event journal and is least likely to
    # have been compacted or truncated by an artifact upload.
    candidates = [path]
    if path.suffix.lower() == ".json":
        candidates.insert(0, path.with_suffix(".jsonl"))
    elif path.suffix.lower() == ".jsonl":
        candidates.append(path.with_suffix(".json"))

    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            if candidate.suffix.lower() == ".jsonl":
                events = load_jsonl(candidate)
                if events:
                    return events
            else:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if isinstance(data.get("events"), list):
                        return [x for x in data["events"] if isinstance(x, dict)]
                    if data.get("type"):
                        return [data]
                if isinstance(data, list):
                    return [x for x in data if isinstance(x, dict)]
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("Cannot read trace %s: %s", candidate, exc)
    return []


def discover_local_results(source_dir: Path, explicit_results: Optional[Path]) -> list[Path]:
    if explicit_results:
        path = explicit_results.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Results file does not exist: {path}")
        return [path]
    root = source_dir.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"--source-dir is not a directory: {root}")
    found = sorted(p.resolve() for p in root.rglob("results.jsonl") if p.is_file())
    if len(found) > 1:
        raise RuntimeError(
            f"Found {len(found)} results.jsonl files under {root}. "
            "Pass --results-file explicitly or point --source-dir to one run directory."
        )
    return found


def _artifact_walk(client: Any, run_id: str) -> list[Any]:
    """Recursively list artifacts for one run."""
    files: list[Any] = []
    visited: set[str] = set()

    def walk(prefix: str) -> None:
        if prefix in visited:
            return
        visited.add(prefix)
        for info in client.list_artifacts(run_id, path=prefix):
            if getattr(info, "is_dir", False):
                walk(info.path)
            else:
                files.append(info)

    walk("")
    return files


def download_run_sources(client: Any, run_id: str, destination: Path) -> tuple[list[Path], dict[str, Path]]:
    """Download results.jsonl and JSON/JSONL trace artifacts from a single run."""
    destination.mkdir(parents=True, exist_ok=True)
    artifact_files = _artifact_walk(client, run_id)
    local_results: list[Path] = []
    artifact_map: dict[str, Path] = {}
    for info in artifact_files:
        remote = str(info.path).replace("\\", "/").lstrip("/")
        low = remote.lower()
        is_results = Path(remote).name.lower() == "results.jsonl"
        is_trace = ("/traces/" in f"/{low}/" or low.startswith("traces/")) and Path(low).suffix in {".json", ".jsonl"}
        if not (is_results or is_trace):
            continue
        try:
            local_string = client.download_artifacts(run_id, remote, str(destination))
            local = Path(local_string).resolve()
            if local.is_file():
                artifact_map[remote] = local
                if is_results:
                    local_results.append(local)
                LOGGER.debug("Downloaded artifact %s -> %s", remote, local)
        except Exception as exc:
            LOGGER.warning("Could not download artifact %s: %s", remote, exc)
    return sorted(set(local_results)), artifact_map


def select_results_file(paths: list[Path], mode: str) -> Path:
    if not paths:
        raise FileNotFoundError(
            "No results.jsonl was found in the selected run artifacts. "
            "Use --source-dir /path/to/the/local/run if its artifacts were not uploaded."
        )
    if len(paths) == 1:
        return paths[0]
    preferred = ("results/results.jsonl",) if mode == "lr5" else ("run/results.jsonl",)
    for p in paths:
        normalized = str(p).replace("\\", "/")
        if any(normalized.endswith(x) for x in preferred):
            return p
    raise RuntimeError(
        "Multiple results.jsonl artifacts found in this run: " + ", ".join(map(str, paths))
        + ". Provide --results-file or --source-dir to disambiguate."
    )


def collect_trace_files(root: Optional[Path], artifact_map: dict[str, Path]) -> list[Path]:
    found: set[Path] = set(artifact_map.values())
    if root and root.is_dir():
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".json", ".jsonl"} and "traces" in p.parts:
                found.add(p.resolve())
    return sorted(found)


def resolve_trace_path(raw: Any, results_file: Path, source_root: Optional[Path], trace_files: list[Path]) -> Optional[Path]:
    if not raw:
        return None
    raw_text = str(raw).replace("\\", "/")
    raw_path = Path(raw_text).expanduser()
    candidates: list[Path] = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    if source_root:
        candidates.append(source_root / raw_path)
        # run-local trace paths are commonly stored as runs/<run>/traces/...
        parts = list(raw_path.parts)
        if "traces" in parts:
            idx = len(parts) - 1 - list(reversed(parts)).index("traces")
            candidates.append(source_root / Path(*parts[idx:]))
        candidates.append(source_root / "traces" / raw_path.name)
    candidates.append(results_file.parent / raw_path)
    candidates.append(results_file.parent / "traces" / raw_path.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Match the suffix beginning at `traces/` against MLflow artifact paths or
    # local paths. This reconciles absolute run paths with artifact_path layout.
    suffix = None
    marker = "traces/"
    if marker in raw_text:
        suffix = raw_text.rsplit(marker, 1)[1]
    if suffix:
        matches = [p for p in trace_files if p.as_posix().endswith("/" + suffix) or p.as_posix().endswith(suffix)]
        if matches:
            # Prefer the exact file extension when possible and JSONL over JSON.
            desired = raw_path.suffix.lower()
            matches.sort(key=lambda p: (0 if p.suffix.lower() == ".jsonl" else 1, 0 if p.suffix.lower() == desired else 1, len(str(p))))
            return matches[0]

    basename = raw_path.name
    matches = [p for p in trace_files if p.name == basename]
    if not matches and basename.lower().endswith(".json"):
        matches = [p for p in trace_files if p.name == Path(basename).with_suffix(".jsonl").name]
    if not matches and basename.lower().endswith(".jsonl"):
        matches = [p for p in trace_files if p.name == Path(basename).with_suffix(".json").name]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        task_match = re.search(r"user_task_\d+", raw_text)
        if task_match:
            narrowed = [p for p in matches if task_match.group(0) in p.as_posix()]
            if len(narrowed) == 1:
                return narrowed[0]
    return None


def infer_task_id(row: dict[str, Any], episode_id: str, trace_path: Path) -> str:
    if row.get("task_id"):
        return str(row["task_id"])
    match = re.search(r"user_task_\d+", episode_id or str(trace_path))
    if match:
        return match.group(0)
    return episode_id or trace_path.stem


def infer_success(row: dict[str, Any], events: list[dict[str, Any]]) -> Optional[bool]:
    for key in ("success", "stand_success", "benchmark_success", "passed", "pass"):
        if key in row and row.get(key) is not None:
            value = row[key]
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            return str(value).strip().lower() in {"true", "1", "yes", "passed", "pass", "success"}
    for event in reversed(events):
        if event.get("type") == "episode_end":
            for key in ("success", "stand_success", "passed"):
                if event.get(key) is not None:
                    return bool(event[key])
    return None


def source_key(trace_path: Path, row: dict[str, Any], mode: str) -> str:
    try:
        digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    except OSError:
        digest = str(trace_path.resolve())
    identity = f"{mode}|{row.get('episode_id')}|{row.get('task_id')}|{row.get('repeat')}|{digest}"
    return hashlib.sha256(identity.encode("utf-8", errors="replace")).hexdigest()


def shorten_tag(value: Any, limit: int = 240) -> str:
    text = as_text(value, "unknown")
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# MLflow span helpers (imperative API: supports explicit parent IDs and run_id)
# ---------------------------------------------------------------------------

@dataclass
class OpenSpan:
    span_id: str
    name: str
    started_ns: Optional[int] = None
    ended: bool = False


@dataclass
class Handoff:
    span: OpenSpan
    role: str
    call_id: Optional[str]
    assignment_id: Optional[str] = None
    assignment_result: Any = None
    assignment_failure: Any = None


@dataclass
class Assignment:
    span: OpenSpan
    role: str
    assignment_id: str
    handoff: Optional[Handoff] = None
    ended: bool = False


class TraceWriter:
    def __init__(self, client: Any, trace_id: str, max_text_chars: int, include_prompts: bool):
        self.client = client
        self.trace_id = trace_id
        self.max_text_chars = max_text_chars
        self.include_prompts = include_prompts
        self.created: list[OpenSpan] = []

    def start(
        self,
        parent: OpenSpan,
        name: str,
        span_type: str,
        event: dict[str, Any],
        inputs: Any = None,
        attributes: Optional[dict[str, Any]] = None,
        start_ns: Optional[int] = None,
    ) -> OpenSpan:
        span = self.client.start_span(
            name=name,
            trace_id=self.trace_id,
            parent_id=parent.span_id,
            span_type=span_type,
            inputs=json_safe(inputs),
            attributes=clean_attributes(attributes or {}),
            start_time_ns=start_ns,
        )
        obj = OpenSpan(
            span_id=str(span.span_id),
            name=name,
            started_ns=start_ns,
            ended=False,
        )
        self.created.append(obj)
        return obj

    def finish(
        self,
        span: OpenSpan,
        outputs: Any = None,
        attributes: Optional[dict[str, Any]] = None,
        end_ns: Optional[int] = None,
        status: str = "OK",
    ) -> None:
        if span.ended:
            return
        kwargs: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": span.span_id,
            "outputs": json_safe(outputs, self.max_text_chars),
            "attributes": clean_attributes(attributes or {}),
            "status": status,
        }
        if end_ns is not None:
            kwargs["end_time_ns"] = end_ns
        self.client.end_span(**kwargs)
        span.ended = True

    def close_open_as_errors(self, end_ns: Optional[int]) -> None:
        for span in reversed(self.created):
            if not span.ended:
                try:
                    self.finish(
                        span,
                        outputs={"migration_warning": "Span had no matching end event"},
                        end_ns=end_ns,
                        status="ERROR",
                    )
                except Exception:
                    LOGGER.exception("Could not close span %s", span.name)


def event_result_text(event: dict[str, Any], max_chars: int) -> str:
    return as_text(event.get("result"), "")[:max_chars]


def _start_llm_span(
    writer: TraceWriter,
    parent: OpenSpan,
    event: dict[str, Any],
    index: int,
    role: str,
    assignment_id: Optional[str],
    model: Any,
) -> None:
    start_ns, end_ns = event_times(event)
    kind = event.get("kind") or "model_call"
    messages = event.get("input_messages")
    llm_inputs: dict[str, Any] = {
        "role": role,
        "kind": kind,
        "message_count": event.get("message_count"),
        "tools_count": event.get("tools_count"),
        "tool_names": event.get("tool_names", []),
    }
    if writer.include_prompts and messages is not None:
        llm_inputs["messages"] = messages
    response_text = event.get("response_text")
    llm_outputs = {
        "response_text": response_text[:writer.max_text_chars] if isinstance(response_text, str) else response_text,
        "tool_calls": event.get("tool_calls", []),
        "finish_reason": event.get("finish_reason"),
        "error": event.get("error"),
    }
    llm_attrs = {
        "llm.role": role,
        "llm.kind": kind,
        "llm.model": model,
        "llm.assignment_id": assignment_id,
        "llm.input_tokens": event.get("input_tokens"),
        "llm.estimated_input_tokens": event.get("estimated_input_tokens"),
        "llm.output_tokens": event.get("output_tokens"),
        "llm.total_tokens": event.get("total_tokens"),
        "llm.token_counter": event.get("token_counter"),
        "llm.message_count": event.get("message_count"),
        "llm.tools_count": event.get("tools_count"),
        "llm.tool_names": event.get("tool_names", []),
        "llm.duration_s": event.get("duration_s"),
        "llm.finish_reason": event.get("finish_reason"),
        "source.timestamp": event.get("timestamp"),
    }
    if writer.include_prompts and messages is not None:
        llm_attrs["llm.input_messages"] = messages
    span = writer.start(
        parent,
        f"Model call #{index:02d} ({role})",
        "LLM",
        event,
        inputs=llm_inputs,
        attributes=llm_attrs,
        start_ns=start_ns,
    )
    event_type = event.get("type")
    status = "ERROR" if event_type in {"model_call_error", "model_call_rejected"} or event.get("error") else "OK"
    writer.finish(
        span,
        outputs=llm_outputs,
        attributes={"llm.error": event.get("error")},
        end_ns=end_ns,
        status=status,
    )


def _start_tool_span(
    writer: TraceWriter,
    parent: OpenSpan,
    event: dict[str, Any],
    index: int,
    role: str,
    assignment_id: Optional[str],
) -> None:
    start_ns, end_ns = event_times(event)
    tool_name = as_text(event.get("tool") or event.get("name") or "unknown_tool")
    args = event.get("arguments")
    result = json_safe(event.get("result"), writer.max_text_chars)
    result_text = as_text(result)
    error = event.get("error")
    span = writer.start(
        parent,
        f"{tool_name} (#{index:02d})",
        "TOOL",
        event,
        inputs={
            "tool": tool_name,
            "arguments": args,
            "arguments_raw": event.get("arguments_raw"),
            "role": role,
            "assignment_id": assignment_id,
        },
        attributes={
            "tool.name": tool_name,
            "tool.role": role,
            "tool.assignment_id": assignment_id,
            "tool.call_id": event.get("call_id"),
            "tool.executed": event.get("executed"),
            "tool.global_tool_index": event.get("global_tool_index"),
            "tool.duration_s": event.get("duration_s"),
            "tool.result_length_chars": len(result_text),
            "tool.error": error,
            "source.timestamp": event.get("timestamp"),
        },
        start_ns=start_ns,
    )
    status = "ERROR" if error or event.get("executed") is False else "OK"
    writer.finish(
        span,
        outputs={
            "result": result,
            "result_preview": result_text[:writer.max_text_chars],
            "result_length_chars": len(result_text),
            "error": error,
        },
        end_ns=end_ns,
        status=status,
    )


def _episode_bounds(events: list[dict[str, Any]], row: dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    start_event = next((e for e in events if e.get("type") in {"episode_trace_start", "episode_trace_resume"}), None)
    if start_event is None:
        start_event = next((e for e in events if e.get("type") == "episode_start"), None)
    end_event = next((e for e in reversed(events) if e.get("type") == "episode_end"), None)
    start_ns = parse_timestamp_ns((start_event or {}).get("timestamp"))
    end_ns = parse_timestamp_ns((end_event or {}).get("timestamp"))
    if start_ns is None and events:
        start_ns = parse_timestamp_ns(events[0].get("timestamp"))
    if end_ns is None and events:
        end_ns = parse_timestamp_ns(events[-1].get("timestamp"))
    return start_ns, end_ns


def build_trace_tags(
    mode: str,
    row: dict[str, Any],
    run_id: str,
    run_number_override: Optional[str],
    task_id: str,
    episode_id: str,
    success: Optional[bool],
    key: str,
    trace_path: Path,
) -> dict[str, str]:
    run_number = run_number_override
    if run_number is None:
        for k in ("run_number", "repeat", "attempt", "iteration"):
            if row.get(k) is not None:
                run_number = str(row[k])
                break
    if run_number is None:
        run_number = "1"
    stand_check = "unknown" if success is None else ("passed" if success else "failed")
    tags = {
        "trace_migration": "true",
        "trace_migration_version": "2",
        "trace_migration_mode": mode.upper(),
        "source_run_id": run_id,
        "source_trace_key": key,
        "task": task_id,
        "task_id": task_id,
        "episode_id": episode_id,
        "version": mode.upper(),
        "run_number": run_number,
        "stand_check": stand_check,
        "benchmark_success": "unknown" if success is None else str(success).lower(),
        "architecture": as_text(row.get("architecture") or row.get("mode") or "unknown"),
        "split": as_text(row.get("split") or "unknown"),
        "series": as_text(row.get("series") or "unknown"),
        "policy": as_text(row.get("policy") or "unknown"),
        "source_trace_file": trace_path.name,
    }
    return {k: shorten_tag(v) for k, v in tags.items()}


def migrate_one_trace(
    client: Any,
    *,
    run_id: str,
    experiment_id: str,
    mode: str,
    row: dict[str, Any],
    events: list[dict[str, Any]],
    trace_path: Path,
    key: str,
    run_number: Optional[str],
    include_prompts: bool,
    max_text_chars: int,
) -> str:
    trace_start_ns, trace_end_ns = _episode_bounds(events, row)
    start_event = next((e for e in events if e.get("type") == "episode_start"), {})
    trace_start_event = next((e for e in events if e.get("type") in {"episode_trace_start", "episode_trace_resume"}), {})
    episode_end = next((e for e in reversed(events) if e.get("type") == "episode_end"), {})
    episode_id = as_text(row.get("episode_id") or start_event.get("episode_id") or trace_start_event.get("episode_id") or trace_path.stem)
    task_id = infer_task_id(row, episode_id, trace_path)
    success = infer_success(row, events)
    tags = build_trace_tags(mode, row, run_id, run_number, task_id, episode_id, success, key, trace_path)
    model = row.get("model") or start_event.get("model") or trace_start_event.get("model")
    query = start_event.get("query")
    architecture = row.get("architecture") or start_event.get("architecture") or start_event.get("mode") or row.get("mode")

    root = client.start_trace(
        name=f"Episode {task_id} ({episode_id})",
        span_type="AGENT",
        inputs=json_safe({
            "task_id": task_id,
            "episode_id": episode_id,
            "query": query,
            "architecture": architecture,
            "mode": row.get("mode") or start_event.get("mode"),
            "model": model,
        }),
        attributes=clean_attributes({
            "episode.lab_version": mode.upper(),
            "episode.model": model,
            "episode.architecture": architecture,
            "episode.model_calls": row.get("model_calls", episode_end.get("model_calls")),
            "episode.tool_calls": row.get("tool_calls", episode_end.get("tool_calls")),
            "episode.input_tokens": row.get("input_tokens", episode_end.get("input_tokens")),
            "episode.output_tokens": row.get("output_tokens", episode_end.get("output_tokens")),
            "episode.duration_s": row.get("duration_s", episode_end.get("duration_s")),
            "episode.failure_reason": row.get("failure_reason", episode_end.get("failure_reason")),
            "episode.failure_category": row.get("failure_category", episode_end.get("failure_category")),
            "episode.state_changed": row.get("state_changed", episode_end.get("state_changed")),
            "source.trace_file": trace_path.name,
            "source.trace_key": key,
            "source.event_count": len(events),
        }),
        tags=tags,
        experiment_id=experiment_id,
        start_time_ns=trace_start_ns,
        run_id=run_id,
    )
    trace_id = str(root.trace_id)
    root_ref = OpenSpan(str(root.span_id), f"Episode {task_id}", trace_start_ns)
    writer = TraceWriter(client, trace_id, max_text_chars, include_prompts)
    assignment_by_id: dict[str, Assignment] = {}
    handoffs: list[Handoff] = []
    last_role = "agent"
    model_index = 0
    tool_index = 0
    handoff_index = 0
    assignment_index = 0

    def parent_for(role: str, assignment_id: Optional[str]) -> OpenSpan:
        if assignment_id and assignment_id in assignment_by_id:
            return assignment_by_id[assignment_id].span
        if role and role not in {"orchestrator", "agent"}:
            for assignment in reversed(list(assignment_by_id.values())):
                if assignment.role == role and not assignment.ended:
                    return assignment.span
        return root_ref

    try:
        for event in events:
            event_type = event.get("type")
            ts_ns = parse_timestamp_ns(event.get("timestamp"))

            if event_type == "orchestrator_handoff_start":
                handoff_index += 1
                tool_name = as_text(event.get("tool") or "ask_worker_agent")
                role = as_text(event.get("role") or tool_name.replace("ask_", "").replace("_agent", ""))
                h_start = ts_ns
                h_span = writer.start(
                    root_ref,
                    f"Delegation {tool_name} (#{handoff_index:02d})",
                    "TOOL",
                    event,
                    inputs={
                        "task": event.get("task"),
                        "arguments": event.get("arguments"),
                        "role": role,
                        "call_id": event.get("call_id"),
                    },
                    attributes={
                        "tool.name": tool_name,
                        "tool.role": role,
                        "tool.call_id": event.get("call_id"),
                        "tool.kind": "agent_delegation",
                        "tool.stand_log_excluded": True,
                    },
                    start_ns=h_start,
                )
                handoffs.append(Handoff(h_span, role, event.get("call_id")))
                continue

            if event_type == "worker_assignment_start":
                assignment_index += 1
                assignment_id = as_text(event.get("assignment_id") or f"assignment_{assignment_index}")
                role = as_text(event.get("role") or "worker")
                handoff = None
                for candidate in reversed(handoffs):
                    if candidate.assignment_id is None and candidate.role == role:
                        handoff = candidate
                        candidate.assignment_id = assignment_id
                        break
                parent = handoff.span if handoff else root_ref
                assignment_span = writer.start(
                    parent,
                    f"Assignment {assignment_id} ({role})",
                    "AGENT",
                    event,
                    inputs={
                        "task": event.get("task"),
                        "role": role,
                        "assignment_id": assignment_id,
                        "received_full_original_query": event.get("received_full_original_query"),
                    },
                    attributes={
                        "agent.role": role,
                        "agent.assignment_id": assignment_id,
                        "agent.tool_names": event.get("worker_tool_names", []),
                        "agent.received_full_original_query": event.get("received_full_original_query"),
                    },
                    start_ns=ts_ns,
                )
                assignment_by_id[assignment_id] = Assignment(assignment_span, role, assignment_id, handoff)
                last_role = role
                continue

            if event_type == "model_call":
                model_index += 1
                role = as_text(event.get("role") or last_role or "agent")
                assignment_id = as_text(event.get("assignment_id") or "") or None
                parent = parent_for(role, assignment_id)
                _start_llm_span(writer, parent, event, model_index, role, assignment_id, model)
                last_role = role
                continue

            if event_type in {"model_call_error", "model_call_rejected"}:
                model_index += 1
                role = as_text(event.get("role") or last_role or "agent")
                assignment_id = as_text(event.get("assignment_id") or "") or None
                parent = parent_for(role, assignment_id)
                _start_llm_span(writer, parent, event, model_index, role, assignment_id, model)
                last_role = role
                continue

            if event_type == "tool_call":
                tool_index += 1
                role = as_text(event.get("role") or last_role or "agent")
                assignment_id = as_text(event.get("assignment_id") or "") or None
                if assignment_id and assignment_id in assignment_by_id:
                    role = assignment_by_id[assignment_id].role
                parent = parent_for(role, assignment_id)
                _start_tool_span(writer, parent, event, tool_index, role, assignment_id)
                continue

            if event_type == "worker_assignment_end":
                assignment_id = as_text(event.get("assignment_id") or "")
                assignment = assignment_by_id.get(assignment_id)
                if assignment and not assignment.ended:
                    output = {
                        "result": event.get("result"),
                        "model_calls": event.get("model_calls"),
                        "failure_reason": event.get("failure_reason"),
                        "tool_outputs": event.get("tool_outputs", []),
                    }
                    writer.finish(
                        assignment.span,
                        outputs=output,
                        attributes={
                            "agent.model_calls": event.get("model_calls"),
                            "agent.failure_reason": event.get("failure_reason"),
                        },
                        end_ns=ts_ns,
                        status="ERROR" if event.get("failure_reason") else "OK",
                    )
                    assignment.ended = True
                    if assignment.handoff:
                        assignment.handoff.assignment_result = event.get("result")
                        assignment.handoff.assignment_failure = event.get("failure_reason")
                continue

            if event_type == "orchestrator_handoff_end":
                role = as_text(event.get("role") or "")
                call_id = event.get("call_id")
                matched = None
                for candidate in reversed(handoffs):
                    if call_id and candidate.call_id == call_id:
                        matched = candidate
                        break
                    if not call_id and (not role or candidate.role == role):
                        matched = candidate
                        break
                if matched:
                    if matched.assignment_id:
                        assignment = assignment_by_id.get(matched.assignment_id)
                        if assignment and not assignment.ended:
                            writer.finish(
                                assignment.span,
                                outputs={
                                    "result": event.get("result"),
                                    "failure_reason": event.get("failure_reason"),
                                    "source": "orchestrator_handoff_end",
                                },
                                end_ns=ts_ns,
                                status="ERROR" if event.get("failure_reason") else "OK",
                            )
                            assignment.ended = True
                    writer.finish(
                        matched.span,
                        outputs={
                            "result": event.get("result"),
                            "failure_reason": event.get("failure_reason"),
                            "assignment_id": matched.assignment_id,
                        },
                        attributes={
                            "tool.failure_reason": event.get("failure_reason"),
                            "tool.stand_log_excluded": event.get("stand_log_excluded", True),
                            "tool.result_length_chars": len(as_text(event.get("result"))),
                        },
                        end_ns=ts_ns,
                        status="ERROR" if event.get("failure_reason") else "OK",
                    )
                    handoffs.remove(matched)
                continue

            if event_type == "fault_runtime_summary":
                # Diagnostic summary only; individual tool calls above are the
                # authoritative TOOL spans and must not be duplicated.
                start_ns, end_ns = event_times(event)
                summary_span = writer.start(
                    root_ref,
                    "Fault runtime summary",
                    "CHAIN",
                    event,
                    inputs={"policy": event.get("policy"), "fault_p": event.get("fault_p")},
                    attributes={"fault.calls_count": len(event.get("calls", []))},
                    start_ns=start_ns,
                )
                writer.finish(summary_span, outputs={"calls": event.get("calls", [])}, end_ns=end_ns)

        # Close unfinished worker spans and delegation spans if the source trace
        # is truncated or the runner failed midway through an assignment.
        for assignment in assignment_by_id.values():
            if not assignment.ended:
                writer.finish(
                    assignment.span,
                    outputs={"migration_warning": "No worker_assignment_end event"},
                    end_ns=trace_end_ns,
                    status="ERROR",
                )
                assignment.ended = True
        for handoff in handoffs:
            writer.finish(
                handoff.span,
                outputs={"migration_warning": "No orchestrator_handoff_end event"},
                end_ns=trace_end_ns,
                status="ERROR",
            )

        root_status = "ERROR" if row.get("error") or as_text(row.get("status")).lower() in {"failed", "error", "crashed"} else "OK"
        client.end_trace(
            trace_id,
            outputs=json_safe({
                "final_answer": row.get("final_answer", episode_end.get("final_answer")),
                "success": success,
                "failure_reason": row.get("failure_reason", episode_end.get("failure_reason")),
                "status": row.get("status", "completed"),
                "error": row.get("error"),
            }, max_text_chars),
            attributes=clean_attributes({
                "episode.success": success,
                "episode.failure_reason": row.get("failure_reason", episode_end.get("failure_reason")),
                "episode.failure_category": row.get("failure_category"),
                "episode.error": row.get("error"),
                "episode.state_changed": row.get("state_changed", episode_end.get("state_changed")),
            }),
            status=root_status,
            end_time_ns=trace_end_ns,
        )
    except Exception:
        # Keep the backend free of open spans if any conversion fails.
        writer.close_open_as_errors(trace_end_ns)
        try:
            client.end_trace(
                trace_id,
                outputs={"migration_error": "Failed while reconstructing child spans"},
                status="ERROR",
                end_time_ns=trace_end_ns,
            )
        except Exception:
            LOGGER.exception("Could not finalize failed trace %s", trace_id)
        raise

    return trace_id


# ---------------------------------------------------------------------------
# Selection, config, manifest, CLI
# ---------------------------------------------------------------------------

def infer_tracking_uri(explicit_uri: Optional[str], config_path: Optional[Path], source_root: Optional[Path]) -> Optional[str]:
    """Use explicit URI, then tracking.uri from the project's agent.yaml, then MLflow env defaults."""
    if explicit_uri:
        return explicit_uri
    candidates: list[Path] = []
    if config_path:
        candidates.append(config_path.expanduser().resolve())
    if source_root:
        candidates.extend([
            source_root / "configs" / "agent.yaml",
            source_root.parent.parent / "configs" / "agent.yaml",
        ])
    candidates.extend([
        Path.cwd() / "configs" / "agent.yaml",
        Path(__file__).resolve().parent / "configs" / "agent.yaml",
    ])
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            try:
                import yaml  # type: ignore
                config = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
                uri = (config.get("tracking") or {}).get("uri") if isinstance(config, dict) else None
            except ImportError:
                text = candidate.read_text(encoding="utf-8")
                match = re.search(r"(?ms)^tracking:\s*\n(?:^[ \t]+.*\n)*?^[ \t]+uri:\s*['\"]?([^'\"\s#]+)", text)
                uri = match.group(1) if match else None
            if uri:
                LOGGER.info("Using MLflow tracking URI from %s", candidate)
                return str(uri)
        except Exception as exc:
            LOGGER.warning("Cannot read tracking configuration %s: %s", candidate, exc)
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    return None


def read_manifest(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        LOGGER.warning("Manifest %s could not be read (%s); starting empty", path, exc)
        return {}


def write_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct one selected AgentDojo MLflow run as hierarchical LR4/LR5/LR6 traces."
    )
    parser.add_argument(
        "--run-id", "--mlflow-run-id", dest="run_id", required=True,
        help="Existing MLflow run ID to which reconstructed traces will be attached.",
    )
    parser.add_argument("--mode", required=True, choices=("lr4", "lr5", "lr6"), help="Source trace format / lab version.")
    parser.add_argument("--tracking-uri", default=None, help="MLflow Tracking URI; overrides project config and MLFLOW_TRACKING_URI.")
    parser.add_argument("--config", type=Path, default=None, help="Optional project agent.yaml with tracking.uri; auto-detected otherwise.")
    parser.add_argument(
        "--source-dir", "--run-dir", dest="source_dir", type=Path, default=None,
        help="Optional local directory of exactly one completed project run (alias: --run-dir).",
    )
    parser.add_argument("--results-file", type=Path, default=None, help="Optional explicit local results.jsonl (overrides results discovery in --source-dir).")
    parser.add_argument("--run-number", default=None, help="Override the run_number trace tag. Otherwise use row.repeat or 1.")
    parser.add_argument("--manifest", type=Path, default=None, help="Import manifest. Defaults to .mlflow_trace_migration_<run-id>.json in current directory.")
    parser.add_argument("--force", action="store_true", help="Ignore local manifest and import selected source traces again.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and print selected episodes without creating MLflow traces.")
    parser.add_argument("--include-prompts", action="store_true", help="Include full input_messages in LLM span inputs (can make traces large).")
    parser.add_argument("--max-text-chars", type=int, default=16000, help="Maximum characters stored for response/result text; default 16000.")
    parser.add_argument("--limit", type=int, default=0, help="Migrate at most N episodes (0 = all episodes in selected run).")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(message)s")
    mode = args.mode.lower()
    source_root = args.source_dir.expanduser().resolve() if args.source_dir else None
    artifact_temp: Optional[tempfile.TemporaryDirectory[str]] = None
    artifact_map: dict[str, Path] = {}
    client = None
    run = None
    tracking_uri = infer_tracking_uri(args.tracking_uri, args.config, source_root)

    try:
        # A local source directory makes dry-run independent from MLflow.
        if source_root:
            result_files = discover_local_results(source_root, args.results_file)
            if not result_files:
                raise FileNotFoundError(f"No results.jsonl found under local run directory: {source_root}")
            results_file = result_files[0]
            trace_files = collect_trace_files(source_root, {})
        else:
            try:
                from mlflow import MlflowClient
            except ImportError as exc:
                raise RuntimeError("MLflow is required to download run artifacts. Install: pip install -U 'mlflow>=3.0'.") from exc
            client = MlflowClient(tracking_uri=tracking_uri) if tracking_uri else MlflowClient()
            run = client.get_run(args.run_id)
            artifact_temp = tempfile.TemporaryDirectory(prefix=f"mlflow_trace_migration_{args.run_id[:8]}_")
            result_files, artifact_map = download_run_sources(client, args.run_id, Path(artifact_temp.name))
            results_file = select_results_file(result_files, mode)
            trace_files = collect_trace_files(None, artifact_map)

        rows = load_jsonl(results_file)
        if not rows:
            raise RuntimeError(f"Results file contains no valid rows: {results_file}")

        jobs: list[dict[str, Any]] = []
        missing_traces: list[str] = []
        seen: set[str] = set()
        for row_index, row in enumerate(rows, 1):
            raw_trace_path = row.get("trace_path") or row.get("trace") or row.get("trace_file")
            trace_path = resolve_trace_path(raw_trace_path, results_file, source_root, trace_files)
            if trace_path is None:
                episode = as_text(row.get("episode_id") or row.get("task_id") or f"row_{row_index}")
                missing_traces.append(f"{episode}: {raw_trace_path!r}")
                continue
            events = load_trace_events(trace_path)
            if not events:
                LOGGER.warning("No recognizable events in trace %s", trace_path)
                continue
            event_types = {e.get("type") for e in events}
            if mode == "lr6" and not ("worker_assignment_start" in event_types or "orchestrator_handoff_start" in event_types):
                # LR6 single-agent episodes are valid; multi episodes without
                # assignment events are still imported as a flat AGENT trace.
                pass
            episode_id = as_text(row.get("episode_id") or events[0].get("episode_id") or trace_path.stem)
            task_id = infer_task_id(row, episode_id, trace_path)
            key = source_key(trace_path, row, mode)
            if key in seen:
                continue
            seen.add(key)
            jobs.append({"row": row, "events": events, "trace_path": trace_path, "key": key,
                         "episode_id": episode_id, "task_id": task_id, "row_index": row_index})

        if not jobs:
            message = "No trace episodes could be resolved for the selected run."
            if missing_traces:
                message += "\nMissing trace paths (first 10):\n  " + "\n  ".join(missing_traces[:10])
                if mode == "lr5":
                    message += "\nLR5's run_lr5.py may not upload raw trace files; pass --source-dir pointing to the local run folder."
            raise RuntimeError(message)

        if args.limit > 0:
            jobs = jobs[:args.limit]

        manifest_path = args.manifest.expanduser().resolve() if args.manifest else Path.cwd() / f".mlflow_trace_migration_{args.run_id}.json"
        manifest = read_manifest(manifest_path)
        imported_map = manifest.get("imported")
        if not isinstance(imported_map, dict):
            imported_map = {}
            manifest["imported"] = imported_map
        pending = [job for job in jobs if args.force or f"{args.run_id}:{job['key']}" not in imported_map]

        LOGGER.info("Selected MLflow run: %s", args.run_id)
        if run is not None:
            LOGGER.info("Run name: %s | experiment_id=%s | status=%s", run.data.tags.get("mlflow.runName", ""), run.info.experiment_id, run.info.status)
        LOGGER.info("Mode: %s | results: %s", mode.upper(), results_file)
        LOGGER.info("Resolved episodes: %d | pending: %d | already imported: %d", len(jobs), len(pending), len(jobs) - len(pending))
        for job in pending:
            row = job["row"]
            success = infer_success(row, job["events"])
            run_no = args.run_number if args.run_number is not None else (row.get("repeat") if row.get("repeat") is not None else 1)
            LOGGER.info("task=%-16s episode=%-48s run_number=%s success=%s events=%d trace=%s",
                        job["task_id"], job["episode_id"], run_no,
                        "unknown" if success is None else success, len(job["events"]), job["trace_path"])
        if missing_traces:
            LOGGER.warning("%d result row(s) had no matching local/remote trace file.", len(missing_traces))
            for item in missing_traces[:5]:
                LOGGER.warning("Missing trace: %s", item)

        if args.dry_run:
            print(f"\nDRY RUN: {len(pending)} episode trace(s) ready; no MLflow writes were made.")
            if mode == "lr5" and source_root is None and missing_traces:
                print("Tip: LR5 run_lr5.py may require --source-dir runs/<local-run-directory> for JSONL source traces.")
            return 0

        if client is None:
            try:
                from mlflow import MlflowClient
            except ImportError as exc:
                raise RuntimeError("MLflow is required for import. Install: pip install -U 'mlflow>=3.0'.") from exc
            client = MlflowClient(tracking_uri=tracking_uri) if tracking_uri else MlflowClient()
            run = client.get_run(args.run_id)
        experiment_id = str(run.info.experiment_id)

        # Fail early with a clear message if this MLflow release cannot link a
        # reconstructed root trace directly to an existing run.
        try:
            start_trace_params = inspect.signature(client.start_trace).parameters
        except (TypeError, ValueError):
            start_trace_params = {}
        if "run_id" not in start_trace_params:
            raise RuntimeError(
                "This MLflow version does not support MlflowClient.start_trace(run_id=...). "
                "Upgrade to a recent MLflow 3.x release: pip install -U 'mlflow>=3.0'."
            )

        imported = 0
        failed = 0
        for index, job in enumerate(pending, 1):
            manifest_key = f"{args.run_id}:{job['key']}"
            try:
                trace_id = migrate_one_trace(
                    client,
                    run_id=args.run_id,
                    experiment_id=experiment_id,
                    mode=mode,
                    row=job["row"],
                    events=job["events"],
                    trace_path=job["trace_path"],
                    key=job["key"],
                    run_number=args.run_number,
                    include_prompts=args.include_prompts,
                    max_text_chars=max(100, args.max_text_chars),
                )
                imported_map[manifest_key] = {
                    "trace_id": trace_id,
                    "episode_id": job["episode_id"],
                    "task_id": job["task_id"],
                    "mode": mode.upper(),
                    "source_trace": str(job["trace_path"]),
                    "imported_at": datetime.now(timezone.utc).isoformat(),
                }
                write_manifest(manifest_path, manifest)
                imported += 1
                LOGGER.info("[%d/%d] imported task=%s trace_id=%s", index, len(pending), job["task_id"], trace_id)
            except Exception as exc:
                failed += 1
                LOGGER.exception("[%d/%d] failed task=%s: %s", index, len(pending), job["task_id"], exc)

        print(f"\nMigration finished: imported={imported}, failed={failed}, skipped={len(jobs) - len(pending)}")
        print(f"MLflow run: {args.run_id}")
        print(f"Manifest: {manifest_path}")
        if imported:
            print("Open the same MLflow run and filter traces by trace_migration=true.")
        return 1 if failed else 0

    except Exception as exc:
        LOGGER.error("Migration stopped: %s", exc)
        if args.log_level == "DEBUG":
            LOGGER.exception("Details")
        return 2
    finally:
        if artifact_temp is not None:
            artifact_temp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
