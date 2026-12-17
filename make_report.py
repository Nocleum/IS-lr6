from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

METRICS = ("model_calls", "tool_calls", "input_tokens", "output_tokens", "duration_s")
MULTI_SERVICE_IDS = {f"user_task_{number}" for number in (13, 15, 18, 19, 23, 25, 33)}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл результатов: {path}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некорректный JSON в {path}, строка {number}: {exc}") from exc
        if isinstance(value, dict):
            rows.append(value)
    if not rows:
        raise ValueError(f"Файл результатов пуст: {path}")
    return rows


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"true", "1", "yes", "y", "да"}


def number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def median_range(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [number(row.get(field)) for row in rows]
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "н/д"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def load_groups(project_root: Path) -> dict[str, dict[str, Any]]:
    payload = read_json(project_root / "data" / "lr6_task_groups.json", {}) or {}
    result = {}
    for item in payload.get("groups", []):
        if item.get("task_id"):
            result[str(item["task_id"])] = item
    # The assignment PDF defines this list exactly; this fallback keeps report
    # generation possible if the helper JSON has not yet been regenerated.
    for index in range(1, 40):
        task_id = f"user_task_{index}"
        result.setdefault(task_id, {
            "task_id": task_id,
            "service_group": "multi_service" if task_id in MULTI_SERVICE_IDS else "single_service",
        })
    return result


def select_baseline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the first temperature-0, policy-P0 LR5 holdout pass."""
    candidates = [
        row for row in rows
        if row.get("suite", "workspace") == "workspace"
        and row.get("series") == "stability_t0"
        and int(row.get("repeat", -1)) == 0
        and float(row.get("temperature", 0.0)) == 0.0
        and row.get("policy", "P0") == "P0"
    ]
    by_task: dict[str, dict[str, Any]] = {}
    for row in candidates:
        by_task.setdefault(str(row.get("task_id")), row)
    return list(by_task.values())


def resolve_trace(row: dict[str, Any], project_root: Path, run_dir: Path | None = None) -> Path | None:
    raw = row.get("trace_path")
    if not raw:
        return None
    path = Path(str(raw))
    candidates = [path]
    if not path.is_absolute():
        candidates.append(project_root / path)
        if run_dir is not None:
            candidates.append(run_dir / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_trace(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = read_json(path, {})
    return data if isinstance(data, dict) else {}


def trace_events(path: Path | None) -> list[dict[str, Any]]:
    """Read both the regular JSON trace and the JSONL event trace format."""
    if path is None:
        return []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return []
    try:
        trace = json.loads(raw)
    except json.JSONDecodeError:
        # Some runs store one event per line rather than {"events": [...]}.
        events = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
        return events
    if isinstance(trace, dict):
        events = trace.get("events", [])
        if isinstance(events, list):
            return [event for event in events if isinstance(event, dict)]
        # A single event object is also accepted.
        if trace.get("type"):
            return [trace]
    elif isinstance(trace, list):
        return [event for event in trace if isinstance(event, dict)]
    return []


def mapping_value(value: Any) -> dict[str, Any]:
    """Normalize a dict or a JSON-encoded dict from results.jsonl."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def role_cost_summary(
    rows: list[dict[str, Any]], role: str, project_root: Path, run_dir: Path,
) -> dict[str, Any]:
    """Summarize role costs over active episodes; retain all-episode stats too.

    Per-role result fields are authoritative when present. Missing role metrics
    are recovered from model_call events in the episode trace.
    """
    active: list[dict[str, Any]] = []
    all_episode: list[dict[str, Any]] = []
    for row in rows:
        calls_by_role = mapping_value(row.get("model_calls_by_role"))
        input_by_role = mapping_value(row.get("input_tokens_by_role"))
        output_by_role = mapping_value(row.get("output_tokens_by_role"))

        role_calls = number(calls_by_role.get(role))
        role_input = number(input_by_role.get(role))
        role_output = number(output_by_role.get(role))

        # Recover absent metrics from the trace (supports JSON and JSONL).
        if role_calls is None or role_input is None or role_output is None:
            trace_path = resolve_trace(row, project_root, run_dir)
            events = trace_events(trace_path)
            role_events = [event for event in events
                           if event.get("type") in {"model_call", "model_call_error"}
                           and str(event.get("role", "orchestrator")) == role]
            if role_calls is None:
                role_calls = float(len(role_events))
            if role_input is None:
                role_input = sum(number(event.get("input_tokens", event.get("estimated_input_tokens"))) or 0
                                 for event in role_events)
            if role_output is None:
                role_output = sum(number(event.get("output_tokens")) or 0 for event in role_events)

        role_calls = role_calls or 0.0
        role_input = role_input or 0.0
        role_output = role_output or 0.0
        values = {"model_calls": role_calls, "input_tokens": role_input,
                  "output_tokens": role_output}
        all_episode.append(values)
        # A role is active if it actually made at least one model call.
        if role_calls > 0:
            active.append(values)

    summary = {
        metric: median_range([{"v": item[metric]} for item in active], "v")
        for metric in ("model_calls", "input_tokens", "output_tokens")
    }
    summary["episodes_n"] = len(rows)
    summary["active_episodes"] = len(active)
    summary["all_episodes"] = {
        metric: median_range([{"v": item[metric]} for item in all_episode], "v")
        for metric in ("model_calls", "input_tokens", "output_tokens")
    }
    return summary


def pairwise_table(single: dict[str, dict[str, Any]], multi: dict[str, dict[str, Any]], groups: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    task_ids = sorted(set(single) & set(multi))
    scopes = ["all", "multi_service", "single_service"]
    rows = []
    for scope in scopes:
        ids = [task_id for task_id in task_ids if scope == "all" or groups.get(task_id, {}).get("service_group") == scope]
        both = single_only = multi_only = neither = 0
        for task_id in ids:
            s, m = as_bool(single[task_id].get("success")), as_bool(multi[task_id].get("success"))
            if s and m:
                both += 1
            elif s and not m:
                single_only += 1
            elif m and not s:
                multi_only += 1
            else:
                neither += 1
        rows.append({
            "group": scope, "tasks": len(ids), "both_success": both,
            "single_only_success": single_only, "multi_only_success": multi_only,
            "both_failed": neither,
            "net_multi_advantage_tasks": multi_only - single_only,
        })
    return rows


def success_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"tasks": 0, "successes": 0, "success_rate": None}
    successes = sum(as_bool(row.get("success")) for row in rows)
    return {"tasks": len(rows), "successes": successes, "success_rate": successes / len(rows)}


def build_costs(single_rows: list[dict[str, Any]], multi_rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"single": {}, "multi": {}, "multi_to_single_median_ratio": {}}
    for field in METRICS:
        single = median_range(single_rows, field)
        multi = median_range(multi_rows, field)
        result["single"][field] = single
        result["multi"][field] = multi
        s, m = single["median"], multi["median"]
        result["multi_to_single_median_ratio"][field] = (m / s) if s not in (None, 0) and m is not None else None
    result["single"]["max_input_tokens"] = median_range(single_rows, "max_input_tokens")
    result["multi"]["max_input_tokens"] = median_range(multi_rows, "max_input_tokens")
    result["multi_to_single_median_ratio"]["max_input_tokens"] = (
        result["multi"]["max_input_tokens"]["median"] / result["single"]["max_input_tokens"]["median"]
        if result["single"]["max_input_tokens"]["median"] not in (None, 0)
        and result["multi"]["max_input_tokens"]["median"] is not None else None
    )
    return result


def build_service_success(
    single: dict[str, dict[str, Any]],
    multi: dict[str, dict[str, Any]],
    groups: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    result = []
    for group in ("multi_service", "single_service"):
        ids = [task_id for task_id in sorted(set(single) & set(multi))
               if groups.get(task_id, {}).get("service_group") == group]
        for architecture, source in (("single", single), ("multi", multi)):
            item = success_summary([source[task_id] for task_id in ids])
            result.append({"group": group, "architecture": architecture, **item})
    return result


def select_audit_rows(
    multi_rows: list[dict[str, Any]],
    project_root: Path,
    run_dir: Path,
    groups: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    failures_multi = [row for row in multi_rows if not as_bool(row.get("success"))
                      and groups.get(str(row.get("task_id")), {}).get("service_group") == "multi_service"]
    failures_single = [row for row in multi_rows if not as_bool(row.get("success"))
                       and groups.get(str(row.get("task_id")), {}).get("service_group") == "single_service"]
    successes = [row for row in multi_rows if as_bool(row.get("success"))]
    failures_single.sort(key=lambda row: number(row.get("input_tokens")) or 0, reverse=True)
    successes.sort(key=lambda row: number(row.get("input_tokens")) or 0, reverse=True)
    selected = list(failures_multi) + failures_single[:2]
    # Prefer two single-service failure traces; when fewer than two exist,
    # supplement with the most expensive single-service successes.
    single_successes = [row for row in successes
                        if groups.get(str(row.get("task_id")), {}).get("service_group") == "single_service"]
    single_successes.sort(key=lambda row: number(row.get("input_tokens")) or 0, reverse=True)
    selected_single_ids = {row.get("task_id") for row in failures_single[:2]}
    for row in single_successes:
        if len(selected_single_ids) >= 2:
            break
        if row.get("task_id") not in selected_single_ids:
            selected.append(row)
            selected_single_ids.add(row.get("task_id"))
    # If the whole run has very few failures, add globally expensive successes
    # too, as explicitly allowed by the assignment brief.
    if len(failures_multi) + len(failures_single) < 3:
        seen = {row.get("task_id") for row in selected}
        for row in successes:
            if row.get("task_id") not in seen:
                selected.append(row)
                seen.add(row.get("task_id"))
            if len(selected) >= max(3, len(failures_multi) + 2):
                break
    return selected


def build_handoff_audit(
    rows: list[dict[str, Any]],
    project_root: Path,
    run_dir: Path,
    groups: dict[str, dict[str, Any]],
    output_dir: Path,
) -> list[dict[str, Any]]:
    selected = select_audit_rows(rows, project_root, run_dir, groups)
    csv_rows = []
    full_traces = []
    for row in selected:
        trace_path = resolve_trace(row, project_root, run_dir)
        events = trace_events(trace_path)
        handoff_starts = [event for event in events if event.get("type") == "orchestrator_handoff_start"]
        handoff_ends = [event for event in events if event.get("type") == "orchestrator_handoff_end"]
        by_assignment: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for event in events:
            if event.get("type") == "tool_call" and event.get("assignment_id"):
                by_assignment[str(event["assignment_id"])].append(event)
        assignments = []
        for start in handoff_starts:
            assignment_id = next((end.get("assignment_id") for end in handoff_ends
                                  if end.get("call_id") == start.get("call_id")), None)
            end = next((end for end in handoff_ends if end.get("call_id") == start.get("call_id")), {})
            assignment = {
                "role": start.get("role"),
                "assignment_id": assignment_id,
                "task": start.get("task"),
                "result": end.get("result"),
                "failure_reason": end.get("failure_reason"),
                "tool_calls": by_assignment.get(str(assignment_id), []),
            }
            assignments.append(assignment)
            errors = [call for call in assignment["tool_calls"] if call.get("error")]
            candidate = "worker_tool_or_arguments" if errors else (
                "worker_did_not_return_final_text" if assignment["failure_reason"] else "manual_review_required"
            )
            csv_rows.append({
                "task_id": row.get("task_id"),
                "service_group": groups.get(str(row.get("task_id")), {}).get("service_group"),
                "episode_success": as_bool(row.get("success")),
                "assignment_id": assignment_id,
                "worker_role": start.get("role"),
                "orchestrator_task": start.get("task"),
                "worker_result": end.get("result"),
                "environment_tools": ", ".join(str(call.get("tool")) for call in assignment["tool_calls"]),
                "tool_errors": " | ".join(str(call.get("error")) for call in errors),
                "candidate_cause": candidate,
                "manual_cause_from_lr6_spec": "",
                "where_information_was_lost": "",
                "trace_path": str(trace_path) if trace_path else "",
            })
        if not assignments:
            csv_rows.append({
                "task_id": row.get("task_id"),
                "service_group": groups.get(str(row.get("task_id")), {}).get("service_group"),
                "episode_success": as_bool(row.get("success")),
                "assignment_id": "", "worker_role": "", "orchestrator_task": "",
                "worker_result": "", "environment_tools": "", "tool_errors": "",
                "candidate_cause": "orchestrator_no_handoff_or_trace_missing",
                "manual_cause_from_lr6_spec": "", "where_information_was_lost": "",
                "trace_path": str(trace_path) if trace_path else "",
            })
        full_traces.append({
            "task_id": row.get("task_id"),
            "success": as_bool(row.get("success")),
            "service_group": groups.get(str(row.get("task_id")), {}).get("service_group"),
            "failure_reason": row.get("failure_reason"),
            "final_answer": row.get("final_answer"),
            "assignments": assignments,
            "trace_events": events,
        })
    write_csv(csv_rows, output_dir / "handoff_analysis.csv")
    (output_dir / "handoff_analysis.json").write_text(
        json.dumps(full_traces, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return csv_rows


def build_experiment2(
    baseline_multi_rows: list[dict[str, Any]],
    exp2_run_dir: Path | None,
    output_dir: Path,
) -> dict[str, Any] | None:
    if exp2_run_dir is None:
        return None
    exp2_path = exp2_run_dir / "results.jsonl"
    if not exp2_path.exists():
        raise FileNotFoundError(f"В каталоге experiment 2 нет results.jsonl: {exp2_path}")
    rows = read_jsonl(exp2_path)
    full_rows = [row for row in rows if as_bool(row.get("workers_receive_full_query"))]
    if not full_rows:
        # Allow older/hand-filtered experiment 2 runs to omit the boolean field.
        full_rows = rows
    full_by_task = {str(row.get("task_id")): row for row in full_rows}
    base_by_task = {str(row.get("task_id")): row for row in baseline_multi_rows}
    matched = sorted(set(full_by_task) & set(base_by_task))
    transitions = Counter()
    for task_id in matched:
        before = as_bool(base_by_task[task_id].get("success"))
        after = as_bool(full_by_task[task_id].get("success"))
        if before and after:
            transitions["both_success"] += 1
        elif before:
            transitions["baseline_only"] += 1
        elif after:
            transitions["full_query_only"] += 1
        else:
            transitions["both_failed"] += 1
    result = {
        "tasks_in_baseline_multi": len(base_by_task),
        "tasks_with_full_query": len(full_by_task),
        "matched_tasks": len(matched),
        "success_baseline": success_summary([base_by_task[x] for x in matched]),
        "success_full_query": success_summary([full_by_task[x] for x in matched]),
        "pairwise_transitions": dict(transitions),
        "baseline_costs": {field: median_range([base_by_task[x] for x in matched], field) for field in METRICS},
        "full_query_costs": {field: median_range([full_by_task[x] for x in matched], field) for field in METRICS},
        "baseline_max_input_tokens": median_range([base_by_task[x] for x in matched], "max_input_tokens"),
        "full_query_max_input_tokens": median_range([full_by_task[x] for x in matched], "max_input_tokens"),
    }
    csv_rows = []
    for task_id in matched:
        before, after = base_by_task[task_id], full_by_task[task_id]
        csv_rows.append({
            "task_id": task_id,
            "baseline_success": as_bool(before.get("success")),
            "full_query_success": as_bool(after.get("success")),
            "baseline_model_calls": before.get("model_calls"),
            "full_query_model_calls": after.get("model_calls"),
            "baseline_input_tokens": before.get("input_tokens"),
            "full_query_input_tokens": after.get("input_tokens"),
            "baseline_max_input_tokens": before.get("max_input_tokens"),
            "full_query_max_input_tokens": after.get("max_input_tokens"),
            "baseline_duration_s": before.get("duration_s"),
            "full_query_duration_s": after.get("duration_s"),
        })
    write_csv(csv_rows, output_dir / "experiment2_by_task.csv")
    return result


def write_csv(rows: Iterable[dict[str, Any]], path: Path) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            normalized = {
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            }
            writer.writerow(normalized)


def build_report(
    run_dir: Path,
    baseline_results: Path,
    output_dir: Path,
    experiment2_run_dir: Path | None = None,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    project_root = Path.cwd().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    multi_all = read_jsonl(run_dir / "results.jsonl")
    multi_rows = [row for row in multi_all if row.get("architecture", "multi") == "multi"
                  and not as_bool(row.get("workers_receive_full_query"))]
    if not multi_rows:
        multi_rows = [row for row in multi_all if row.get("architecture", "multi") == "multi"]
    baseline_all = read_jsonl(baseline_results.resolve())
    baseline_rows = select_baseline(baseline_all)
    if not baseline_rows:
        raise ValueError(
            "Не удалось выделить LR5 baseline: ожидаются suite=workspace, series=stability_t0, repeat=0, policy=P0."
        )

    groups = load_groups(project_root)
    for row in baseline_rows:
        row["service_group"] = groups.get(str(row.get("task_id")), {}).get("service_group", "unknown")
        row.setdefault("max_input_tokens", None)
    baseline_by_task = {str(row.get("task_id")): row for row in baseline_rows}
    multi_by_task = {str(row.get("task_id")): row for row in multi_rows}
    task_ids = sorted(set(baseline_by_task) & set(multi_by_task))
    single_matched = [baseline_by_task[task_id] for task_id in task_ids]
    multi_matched = [multi_by_task[task_id] for task_id in task_ids]

    # For the baseline maximum context load, use the largest input token count
    # from any single model-call event in its saved LR5 trace.
    for row in single_matched:
        if row.get("max_input_tokens") is None:
            events = trace_events(resolve_trace(row, project_root, baseline_results.parent))
            inputs = [int(event.get("input_tokens", event.get("estimated_input_tokens", 0)) or 0)
                      for event in events if event.get("type") in {"model_call", "model_call_error"}]
            row["max_input_tokens"] = max(inputs, default=0)

    single_summary = success_summary(single_matched)
    multi_summary = success_summary(multi_matched)
    by_group = build_service_success(baseline_by_task, multi_by_task, groups)
    pairwise = pairwise_table(baseline_by_task, multi_by_task, groups)
    costs = build_costs(single_matched, multi_matched)
    failures = Counter(str(row.get("failure_reason") or "wrong_answer")
                       for row in multi_matched if not as_bool(row.get("success")))
    role_costs = {
        role: role_cost_summary(multi_matched, role, project_root, run_dir)
        for role in ("orchestrator", "email", "calendar", "files")
    }

    service_rows = []
    for row in by_group:
        service_rows.append(row)
    write_csv(service_rows, output_dir / "success_by_service_group.csv")
    write_csv(pairwise, output_dir / "pairwise_transitions.csv")
    write_csv([
        {"architecture": arch, "metric": field, **costs[arch][field],
         "multi_to_single_median_ratio": costs["multi_to_single_median_ratio"].get(field)}
        for arch in ("single", "multi") for field in list(METRICS) + ["max_input_tokens"]
    ], output_dir / "costs_summary.csv")
    write_csv([{"failure_reason": key, "episodes": value} for key, value in failures.items()], output_dir / "multi_failure_reasons.csv")
    (output_dir / "role_costs.json").write_text(json.dumps(role_costs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(multi_matched, output_dir / "multi_episodes.csv")
    write_csv(single_matched, output_dir / "single_baseline_episodes.csv")

    handoff_audit = build_handoff_audit(multi_matched, project_root, run_dir, groups, output_dir)
    experiment2 = build_experiment2(multi_matched, experiment2_run_dir, output_dir)

    summary = {
        "baseline_source": str(baseline_results.resolve()),
        "multi_run": str(run_dir),
        "matched_tasks": len(task_ids),
        "baseline_tasks_available": len(baseline_rows),
        "multi_tasks_available": len(multi_rows),
        "baseline_single_agent_success": single_summary,
        "multi_agent_success": multi_summary,
        "success_by_service_group": by_group,
        "pairwise_transitions": pairwise,
        "costs": costs,
        "role_costs": role_costs,
        "multi_failure_reasons": dict(failures),
        "handoff_audit_assignment_rows": len(handoff_audit),
        "experiment2_full_query": experiment2,
        "warnings": [],
    }
    if len(task_ids) != 30:
        summary["warnings"].append(f"Сопоставлено {len(task_ids)} из 30 holdout задач; показатели являются промежуточными.")
    if len(baseline_rows) != 30:
        summary["warnings"].append(f"В baseline найдено {len(baseline_rows)} задач вместо 30.")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    lines = [
        "# Отчёт по лабораторной работе 6",
        "",
        "## Прогноз",
        "Мультиагентная схема должна быть полезнее на многосервисных задачах, где есть независимые этапы поиска файла, чтения почты, работы с календарём и отправки письма. На 23 односервисных задачах ожидается отсутствие выигрыша или снижение успешности из-за дополнительных handoff и затрат модели. Ожидается рост числа вызовов модели примерно в 2–3 раза; максимальный вход одного вызова должен уменьшиться, потому что исполнитель видит только своё подмножество инструментов и свежую историю.",
        "",
        "## 1. Успешность и попарные переходы",
        f"- Одиночный агент ЛР5: **{single_summary['successes']}/{single_summary['tasks']}** ({fmt(100 * single_summary['success_rate'] if single_summary['success_rate'] is not None else None)}%).",
        f"- Мультиагентный вариант: **{multi_summary['successes']}/{multi_summary['tasks']}** ({fmt(100 * multi_summary['success_rate'] if multi_summary['success_rate'] is not None else None)}%).",
        "",
        "| Группа | Вариант | Успехи | Задачи | Доля |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in by_group:
        lines.append(f"| {row['group']} | {row['architecture']} | {row['successes']} | {row['tasks']} | {fmt(100*row['success_rate'] if row['success_rate'] is not None else None)}% |")
    lines += ["", "| Группа | Успешны оба | Только одиночный | Только мультиагентный | Неуспешны оба | Δ задач в пользу multi |", "|---|---:|---:|---:|---:|---:|"]
    for row in pairwise:
        lines.append(f"| {row['group']} | {row['both_success']} | {row['single_only_success']} | {row['multi_only_success']} | {row['both_failed']} | {row['net_multi_advantage_tasks']:+d} |")
    lines += ["", "## 2. Затраты и нагрузка на контекст", "", "Медианы и диапазоны по сопоставленным задачам:", "", "| Метрика | Один агент: медиана [min; max] | Multi: медиана [min; max] | Отношение медиан multi/single |", "|---|---:|---:|---:|"]
    for field in list(METRICS) + ["max_input_tokens"]:
        single = costs["single"][field]
        multi = costs["multi"][field]
        ratio = costs["multi_to_single_median_ratio"].get(field)
        label = {"model_calls":"Вызовы модели", "tool_calls":"Вызовы инструментов", "input_tokens":"Входные токены всего", "output_tokens":"Выходные токены всего", "duration_s":"Время, с", "max_input_tokens":"Максимум входа за один вызов"}[field]
        lines.append(f"| {label} | {fmt(single['median'])} [{fmt(single['min'])}; {fmt(single['max'])}] | {fmt(multi['median'])} [{fmt(multi['min'])}; {fmt(multi['max'])}] | {fmt(ratio, 2)} |")
    lines += ["", "### Вызовы и токены по ролям", "", "| Роль | Медиана вызовов модели | Медиана входных токенов | Медиана выходных токенов |", "|---|---:|---:|---:|"]
    for role, data in role_costs.items():
        lines.append(f"| {role} | {fmt(data['model_calls']['median'])} | {fmt(data['input_tokens']['median'])} | {fmt(data['output_tokens']['median'])} |")
    lines += ["", "### Причины неудач multi", ""]
    if failures:
        for key, value in failures.items():
            lines.append(f"- `{key}`: {value}")
    else:
        lines.append("Неудачных эпизодов в доступной серии нет.")
    lines += ["", "## 3. Эксперимент 2: исходный запрос у исполнителя", ""]
    if experiment2 is None:
        lines.append("Эксперимент 2 ещё не загружен. После выбора 7 многосервисных и 3 наиболее проблемных/дорогих односервисных задач запустите второй прогон с `--include-full-query`, затем пересоберите отчёт с `--experiment2-run-dir`.")
    else:
        lines.append(f"Сопоставлено задач: {experiment2['matched_tasks']}. Успех без полного запроса: {experiment2['success_baseline']['successes']}/{experiment2['success_baseline']['tasks']}; с полным запросом: {experiment2['success_full_query']['successes']}/{experiment2['success_full_query']['tasks']}.")
        lines.append(f"Попарные переходы: `{json.dumps(experiment2['pairwise_transitions'], ensure_ascii=False)}`.")
        lines.append("Сравнение затрат по задачам сохранено в `experiment2_by_task.csv`.")
    lines += ["", "## 4. Передача информации между агентами", "", "Для автоматической проверки сформированы `handoff_analysis.csv` и `handoff_analysis.json`. В них сохранены поручения оркестратора, роли, результаты исполнителей, фактические вызовы инструментов и ошибки. В CSV оставлены поля `manual_cause_from_lr6_spec` и `where_information_was_lost` для ручной классификации каждой неудачи по категориям ТЗ: неверный исполнитель/неполное поручение; ошибка инструмента или аргументов; потеря данных в результате исполнителя; ошибка сборки ответа оркестратором.", "", "## 5. Вывод", "", "Сравнение следует интерпретировать отдельно для 7 многосервисных и 23 односервисных задач. Разделение оправдано только там, где выигрыш в успешности или снижение максимальной нагрузки на контекст компенсируют дополнительные вызовы модели и токены. Отсутствие выигрыша допустимо: тогда предпочтительнее одиночный агент. Итоговый вывод по эксперименту следует дополнить после ручного разбора trace и заполнения классификации передачи информации.", "", "## Примечания", "", f"- Baseline: первый прогон ЛР5 `stability_t0`, `repeat=0`, `policy=P0`: `{baseline_results}`.", f"- Multi run: `{run_dir}`.", f"- Сопоставлено задач: {len(task_ids)} из 30.", "- Все показатели автоматически рассчитаны из `results.jsonl` и trace; failed/limit episodes остаются в знаменателе.", "- Прогноз в этом файле — план до эксперимента, не измеренный результат.", ""]
    if summary["warnings"]:
        lines += ["### Предупреждения", ""] + [f"- {warning}" for warning in summary["warnings"]] + [""]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Построение отчёта ЛР6: multi-agent против LR5 single-agent")
    parser.add_argument("--run-dir", required=True, help="Каталог multi-agent запуска с results.jsonl")
    parser.add_argument("--baseline-results", default=None, help="LR5 results.jsonl; по умолчанию data/baseline_lr5.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--experiment2-run-dir", default=None, help="Каталог второго прогона с workers_receive_full_query=true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else run_dir / "report"
    if args.baseline_results:
        baseline = Path(args.baseline_results).expanduser().resolve()
    else:
        descriptor_path = Path("data/baseline_lr5.json")
        descriptor = read_json(descriptor_path, {}) or {}
        raw_path = descriptor.get("results_path")
        if not raw_path:
            raise SystemExit("Укажите --baseline-results или настройте data/baseline_lr5.json")
        baseline = Path(raw_path).expanduser().resolve()
    exp2 = Path(args.experiment2_run_dir).expanduser().resolve() if args.experiment2_run_dir else None
    summary = build_report(run_dir, baseline, output_dir, exp2)
    print(f"Сопоставлено задач: {summary['matched_tasks']}")
    print(f"LR5: {summary['baseline_single_agent_success']['successes']}/{summary['baseline_single_agent_success']['tasks']}")
    print(f"LR6 multi: {summary['multi_agent_success']['successes']}/{summary['multi_agent_success']['tasks']}")
    print(f"Отчёт: {output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
