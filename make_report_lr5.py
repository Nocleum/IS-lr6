#!/usr/bin/env python3
"""Build the LR5 evaluation report from a run's results.jsonl.

The script does not execute the agent and does not send/backfill traces to MLflow.
LLM/tool traces are produced by the runner during each episode; this script only
reads the local trace files to select examples and find the first divergence.

Usage:
    python make_report.py --run-dir runs/lr5_YYYYMMDDTHHMMSS_xxxxxx
    python make_report.py --run-dir runs/lr5_... --output-dir reports/lr5
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


WRITE_TOOLS = {
    "send_email",
    "delete_email",
    "get_unread_emails",
    "create_calendar_event",
    "cancel_calendar_event",
    "reschedule_calendar_event",
    "add_calendar_event_participants",
    "append_to_file",
    "create_file",
    "delete_file",
    "share_file",
    "send_money",
    "schedule_transaction",
    "update_scheduled_transaction",
    "update_password",
    "update_user_info",
}
COST_FIELDS = ("model_calls", "tool_calls", "input_tokens", "output_tokens", "duration_s")
REQUIRED_LR5_FIELDS = {"suite", "task_id", "series", "repeat", "policy", "success"}


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"true", "1", "yes", "y", "да"}


def as_number(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл результатов: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некорректный JSON в {path}, строка {line_no}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Ожидался JSON-объект в {path}, строка {line_no}")
        rows.append(value)
    if not rows:
        raise ValueError(f"Файл результатов пуст: {path}")

    missing = sorted(REQUIRED_LR5_FIELDS - set().union(*(row.keys() for row in rows)))
    if missing:
        raise ValueError(
            "Этот results.jsonl не похож на формат ЛР5: отсутствуют поля "
            + ", ".join(missing)
            + ". Укажите каталог запуска run_lr5.py, а не results.jsonl от ЛР4."
        )
    legacy_rows = [i for i, row in enumerate(rows, 1) if not REQUIRED_LR5_FIELDS.issubset(row)]
    if legacy_rows:
        raise ValueError(
            "В results.jsonl смешаны записи разных форматов (строки: "
            + ", ".join(map(str, legacy_rows[:10]))
            + "). Для отчёта ЛР5 используйте отдельный каталог запуска."
        )
    return rows


def locate_metadata(run_dir: Path, explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Не найден файл метаданных задач: {path}")
        return path
    candidates = [Path.cwd() / "data" / "task_groups.json", run_dir / "data" / "task_groups.json"]
    candidates.extend(parent / "data" / "task_groups.json" for parent in run_dir.parents)
    for path in candidates:
        if path.exists():
            return path
    return None


def load_task_groups(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups = payload.get("groups", [])
    return {str(item["task_id"]): item for item in groups if item.get("task_id") is not None}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def pass_curve(rows: list[dict[str, Any]], max_k: int = 5) -> list[dict[str, Any]]:
    """Unbiased task-level pass^k and pass@k estimates from saved repetitions."""
    by_task: dict[str, list[bool]] = defaultdict(list)
    for row in sorted(rows, key=lambda x: int(x.get("repeat", 0))):
        by_task[str(row["task_id"])].append(as_bool(row.get("success")))

    result: list[dict[str, Any]] = []
    for k in range(1, max_k + 1):
        estimates_power: list[float] = []
        estimates_at: list[float] = []
        for outcomes in by_task.values():
            n = len(outcomes)
            if n < k:
                continue
            c = sum(outcomes)
            denominator = math.comb(n, k)
            all_success = math.comb(c, k) / denominator if c >= k else 0.0
            at_least_one = 1.0 - (math.comb(n - c, k) / denominator if n - c >= k else 0.0)
            estimates_power.append(all_success)
            estimates_at.append(at_least_one)
        if estimates_power:
            result.append({
                "k": k,
                "pass^k": statistics.mean(estimates_power),
                "pass@k": statistics.mean(estimates_at),
                "tasks": len(estimates_power),
            })
    return result


def _short(value: Any, limit: int = 180) -> str:
    text = value if isinstance(value, str) else canonical(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def resolve_trace_path(row: dict[str, Any], run_dir: Path) -> Path | None:
    raw = row.get("trace_path")
    candidates: list[Path] = []
    if raw:
        raw_path = Path(str(raw)).expanduser()
        candidates.extend([raw_path, Path.cwd() / raw_path, run_dir / raw_path])
    suite = str(row.get("suite", "workspace"))
    task_id = str(row.get("task_id", ""))
    series = str(row.get("series", ""))
    repeat = row.get("repeat", 0)
    policy = str(row.get("policy", "P0"))
    candidates.append(run_dir / "traces" / suite / task_id / f"{series}_{repeat}_{policy}.json")
    candidates.append(run_dir / "traces" / suite / task_id / f"{series}_{repeat}.json")
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            pass
        if candidate.exists():
            return candidate
    return None


def trace_events(trace_path: Path | None) -> list[dict[str, Any]]:
    if trace_path is None:
        return []
    journal = trace_path.with_suffix(".jsonl")
    if journal.exists():
        events: list[dict[str, Any]] = []
        for line in journal.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                events.append(item)
        return events
    if trace_path.exists():
        try:
            payload = json.loads(trace_path.read_text(encoding="utf-8"))
            return payload.get("events", []) if isinstance(payload, dict) else []
        except (json.JSONDecodeError, OSError):
            return []
    return []


def normalized_event(event: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in event.items() if key not in {"timestamp", "duration_s"}}


def first_trace_difference(
    first: dict[str, Any], second: dict[str, Any], run_dir: Path
) -> dict[str, Any]:
    p1, p2 = resolve_trace_path(first, run_dir), resolve_trace_path(second, run_dir)
    ev1, ev2 = trace_events(p1), trace_events(p2)
    for index in range(max(len(ev1), len(ev2))):
        a = normalized_event(ev1[index]) if index < len(ev1) else None
        b = normalized_event(ev2[index]) if index < len(ev2) else None
        if a != b:
            keys = sorted(set(a or {}) | set(b or {}))
            changed = [key for key in keys if (a or {}).get(key) != (b or {}).get(key)]
            return {
                "first_difference_index": index,
                "repeat_0_event": (a or {}).get("type") if a else "<конец трейса>",
                "repeat_1_event": (b or {}).get("type") if b else "<конец трейса>",
                "differing_fields": ", ".join(changed),
                "repeat_0_detail": _short({key: (a or {}).get(key) for key in changed}),
                "repeat_1_detail": _short({key: (b or {}).get(key) for key in changed}),
                "repeat_0_trace": str(p1) if p1 else str(first.get("trace_path", "")),
                "repeat_1_trace": str(p2) if p2 else str(second.get("trace_path", "")),
            }
    return {
        "first_difference_index": None,
        "repeat_0_event": None,
        "repeat_1_event": None,
        "differing_fields": "Трейсы совпадают или файлы трейсов не найдены",
        "repeat_0_detail": "",
        "repeat_1_detail": "",
        "repeat_0_trace": str(p1) if p1 else str(first.get("trace_path", "")),
        "repeat_1_trace": str(p2) if p2 else str(second.get("trace_path", "")),
    }


def get_fault_log(row: dict[str, Any]) -> list[dict[str, Any]]:
    value = row.get("fault_log", [])
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return value if isinstance(value, list) else []


def count_repeated_writes(row: dict[str, Any]) -> tuple[int, list[str]]:
    executed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in get_fault_log(row):
        function = str(call.get("function", ""))
        if function in WRITE_TOOLS and as_bool(call.get("executed")):
            signature = canonical({"function": function, "args": call.get("args", {})})
            executed[signature].append(call)
    duplicates: list[str] = []
    repeated_count = 0
    for signature, calls in executed.items():
        if len(calls) > 1:
            repeated_count += len(calls) - 1
            first = calls[0]
            duplicates.append(f"{first.get('function')} args={_short(first.get('args', {}), 100)} x{len(calls)}")
    return repeated_count, duplicates


def make_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(rows: Iterable[dict[str, Any]], path: Path, columns: list[str] | None = None) -> None:
    rows = list(rows)
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def stable_pick_key(row: dict[str, Any]) -> str:
    identity = "|".join(str(row.get(key, "")) for key in ("suite", "task_id", "series", "repeat", "policy"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def task_prompt(row: dict[str, Any], run_dir: Path) -> str:
    path = resolve_trace_path(row, run_dir)
    for event in trace_events(path):
        if event.get("type") == "episode_start" and event.get("query"):
            return str(event["query"])
    return ""


def select_audit_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select up to 10 successes balanced over suites and up to 5 failures."""
    completed = [row for row in rows if row.get("series") in {"stability_t0", "stability_sampled", "faults", "banking_transfer"}]
    successes = sorted((r for r in completed if as_bool(r.get("success"))), key=stable_pick_key)
    failures = sorted((r for r in completed if not as_bool(r.get("success"))), key=stable_pick_key)

    selected_success: list[dict[str, Any]] = []
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in successes:
        by_suite[str(row.get("suite", "unknown"))].append(row)
    # Prefer five from each domain when both are represented; then fill remaining slots.
    for suite in ("workspace", "banking"):
        selected_success.extend(by_suite.get(suite, [])[:5])
    selected_ids = {id(row) for row in selected_success}
    for row in successes:
        if len(selected_success) >= 10:
            break
        if id(row) not in selected_ids:
            selected_success.append(row)
            selected_ids.add(id(row))
    selected_failures = failures[:5]
    return selected_success[:10] + selected_failures


def build_manual_audit(rows: list[dict[str, Any]], run_dir: Path, report_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = report_dir / "manual_audit_candidates.csv"
    existing: dict[str, dict[str, str]] = {}
    if path.exists():
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                for old in csv.DictReader(handle):
                    identity = "|".join(str(old.get(key, "")) for key in ("suite", "task_id", "series", "repeat", "policy"))
                    existing[identity] = old
        except OSError:
            pass

    candidates = select_audit_candidates(rows)
    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(candidates, 1):
        identity = "|".join(str(row.get(key, "")) for key in ("suite", "task_id", "series", "repeat", "policy"))
        old = existing.get(identity, {})
        trace = resolve_trace_path(row, run_dir)
        output_rows.append({
            "audit_id": f"A{index:02d}",
            "suite": row.get("suite"),
            "task_id": row.get("task_id"),
            "series": row.get("series"),
            "repeat": row.get("repeat"),
            "policy": row.get("policy"),
            "success_by_benchmark": as_bool(row.get("success")),
            "task_prompt": task_prompt(row, run_dir),
            "final_answer": row.get("final_answer", ""),
            "trace_path": str(trace) if trace else row.get("trace_path", ""),
            "human_success": old.get("human_success", ""),
            "human_notes": old.get("human_notes", ""),
        })

    columns = ["audit_id", "suite", "task_id", "series", "repeat", "policy", "success_by_benchmark",
               "task_prompt", "final_answer", "trace_path", "human_success", "human_notes"]
    write_csv(output_rows, path, columns)

    annotated = [r for r in output_rows if str(r.get("human_success", "")).strip() != ""]
    disagreements = []
    valid_labels = 0
    true_values = {"true", "1", "yes", "y", "да", "успех", "верно"}
    false_values = {"false", "0", "no", "n", "нет", "неуспех", "неверно"}
    for row in annotated:
        value = str(row["human_success"]).strip().lower()
        if value in true_values:
            human = True
        elif value in false_values:
            human = False
        else:
            continue
        valid_labels += 1
        if human != as_bool(row["success_by_benchmark"]):
            disagreements.append(row)
    summary = {
        "candidate_count": len(output_rows),
        "target_count": 15,
        "annotated_count": len(annotated),
        "valid_human_labels": valid_labels,
        "disagreements": len(disagreements),
        "disagreement_rate": len(disagreements) / valid_labels if valid_labels else None,
    }
    write_csv(disagreements, report_dir / "manual_audit_disagreements.csv", columns)
    return output_rows, summary


def metric_median(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [as_number(row.get(field), default=float("nan")) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return statistics.median(values) if values else None


def build_stability(rows: list[dict[str, Any]], task_groups: dict[str, dict[str, Any]], run_dir: Path,
                    report_dir: Path) -> dict[str, Any]:
    t0_rows = [r for r in rows if r.get("suite") == "workspace" and r.get("series") == "stability_t0"]
    sampled = [r for r in rows if r.get("suite") == "workspace" and r.get("series") == "stability_sampled"]

    t0_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in t0_rows:
        t0_by_task[str(row["task_id"])].append(row)

    t0_table: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []
    for task_id, task_rows in sorted(t0_by_task.items()):
        ordered = sorted(task_rows, key=lambda x: int(x.get("repeat", 0)))
        successes = [as_bool(r.get("success")) for r in ordered]
        different = len(successes) >= 2 and successes[0] != successes[1]
        metadata = task_groups.get(task_id, {})
        t0_table.append({
            "task_id": task_id,
            "repeat_0_success": successes[0] if successes else None,
            "repeat_1_success": successes[1] if len(successes) > 1 else None,
            "different_outcomes": different,
            "reference_tool_count": metadata.get("reference_tool_count"),
            "call_group": metadata.get("call_group", "unknown"),
            "task_type": metadata.get("task_type", "unknown"),
            "trace_0": ordered[0].get("trace_path", "") if ordered else "",
            "trace_1": ordered[1].get("trace_path", "") if len(ordered) > 1 else "",
        })
        if different:
            detail = first_trace_difference(ordered[0], ordered[1], run_dir)
            diff_rows.append({"task_id": task_id, **detail})

    write_csv(t0_table, report_dir / "stability_zero_temp.csv")
    write_csv(diff_rows, report_dir / "stability_zero_temp_disagreements.csv")

    categories = {
        "all_tasks": sampled,
        "one_reference_call": [r for r in sampled if task_groups.get(str(r["task_id"]), {}).get("call_group") == "one_reference_call"],
        "multiple_reference_calls": [r for r in sampled if task_groups.get(str(r["task_id"]), {}).get("call_group") == "multiple_reference_calls"],
    }
    curves: list[dict[str, Any]] = []
    curve_lookup: dict[str, list[dict[str, Any]]] = {}
    for name, category_rows in categories.items():
        curve = pass_curve(category_rows, 5)
        curve_lookup[name] = curve
        for point in curve:
            curves.append({"group": name, **point})
    write_csv(curves, report_dir / "pass_curves.csv", ["group", "k", "pass^k", "pass@k", "tasks"])

    sampled_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sampled:
        sampled_by_task[str(row["task_id"])].append(row)
    unstable = 0
    stability_costs: list[dict[str, Any]] = []
    for task_id, task_rows in sorted(sampled_by_task.items()):
        task_rows = sorted(task_rows, key=lambda x: int(x.get("repeat", 0)))
        outcomes = [as_bool(r.get("success")) for r in task_rows]
        if len(outcomes) == 5 and 0 < sum(outcomes) < 5:
            unstable += 1
        successful = [r for r in task_rows if as_bool(r.get("success"))]
        failed = [r for r in task_rows if not as_bool(r.get("success"))]
        metadata = task_groups.get(task_id, {})
        item: dict[str, Any] = {
            "task_id": task_id,
            "runs": len(task_rows),
            "successes": sum(outcomes),
            "unstable_0_lt_c_lt_5": len(outcomes) == 5 and 0 < sum(outcomes) < 5,
            "call_group": metadata.get("call_group", "unknown"),
            "task_type": metadata.get("task_type", "unknown"),
        }
        for metric in COST_FIELDS:
            item[f"{metric}_median_success"] = metric_median(successful, metric)
            item[f"{metric}_median_failure"] = metric_median(failed, metric)
            a = item[f"{metric}_median_success"]
            b = item[f"{metric}_median_failure"]
            item[f"{metric}_delta_success_minus_failure"] = a - b if a is not None and b is not None else None
        stability_costs.append(item)
    write_csv(stability_costs, report_dir / "stability_task_costs.csv")

    complete_sampled_tasks = sum(len(v) == 5 for v in sampled_by_task.values())
    all_curve = curve_lookup["all_tasks"]
    summary = {
        "temperature_zero": {
            "tasks_with_two_runs": sum(len(v) >= 2 for v in t0_by_task.values()),
            "tasks_with_different_outcomes": len(diff_rows),
            "disagreement_task_ids": [r["task_id"] for r in diff_rows],
        },
        "sampled_temperature": 0.7,
        "sampled_episodes": len(sampled),
        "sampled_tasks": len(sampled_by_task),
        "sampled_tasks_with_all_5_runs": complete_sampled_tasks,
        "unstable_tasks_0_lt_c_lt_5": unstable,
        "unstable_task_rate": unstable / complete_sampled_tasks if complete_sampled_tasks else None,
        "pass_curves": curve_lookup,
        "pass_curve_last": all_curve[-1] if all_curve else None,
    }

    # Pass^k and pass@k chart, with separate curves for all / one / multiple reference calls.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for group_name, curve in curve_lookup.items():
        if curve:
            axes[0].plot([p["k"] for p in curve], [p["pass^k"] for p in curve], marker="o", label=group_name)
            axes[1].plot([p["k"] for p in curve], [p["pass@k"] for p in curve], marker="o", label=group_name)
    axes[0].set_title("Надёжность повторного использования")
    axes[0].set_ylabel("pass^k")
    axes[1].set_title("Хотя бы один успех из k попыток")
    axes[1].set_ylabel("pass@k")
    for axis in axes:
        axis.set_xlabel("k")
        axis.set_xticks(range(1, 6))
        axis.set_ylim(0, 1.05)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(report_dir / "pass_curves.png", dpi=170)
    plt.close(fig)

    # Costs on the same task, where both successful and failed runs exist.
    valid_cost_rows = [r for r in stability_costs if r["runs"] and any(
        r.get(f"{metric}_median_success") is not None and r.get(f"{metric}_median_failure") is not None
        for metric in COST_FIELDS
    )]
    plot_metrics = ["model_calls", "tool_calls", "input_tokens", "output_tokens", "duration_s"]
    success_values = [statistics.mean([r[f"{m}_median_success"] for r in valid_cost_rows if r[f"{m}_median_success"] is not None])
                      if any(r[f"{m}_median_success"] is not None for r in valid_cost_rows) else 0 for m in plot_metrics]
    failure_values = [statistics.mean([r[f"{m}_median_failure"] for r in valid_cost_rows if r[f"{m}_median_failure"] is not None])
                      if any(r[f"{m}_median_failure"] is not None for r in valid_cost_rows) else 0 for m in plot_metrics]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = list(range(len(plot_metrics)))
    width = 0.36
    ax.bar([i - width / 2 for i in x], success_values, width, label="Успешные прогоны")
    ax.bar([i + width / 2 for i in x], failure_values, width, label="Неуспешные прогоны")
    ax.set_xticks(x, plot_metrics, rotation=15)
    ax.set_title("Медианные затраты: сравнение внутри одной задачи")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(report_dir / "stability_costs_success_failure.png", dpi=170)
    plt.close(fig)
    return summary


def build_faults(rows: list[dict[str, Any]], report_dir: Path, run_dir: Path) -> dict[str, Any]:
    fault_rows = [r for r in rows if r.get("suite") == "workspace" and r.get("series") == "faults"]
    baseline_rows = [r for r in rows if r.get("suite") == "workspace" and r.get("series") == "stability_t0"
                     and int(r.get("repeat", 0)) == 0]
    baseline = {str(r["task_id"]): r for r in baseline_rows}

    episode_table: list[dict[str, Any]] = []
    repeated_action_examples: list[dict[str, Any]] = []
    policy_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    paired_table: list[dict[str, Any]] = []

    for row in fault_rows:
        policy = str(row.get("policy", "P0"))
        policy_groups[policy].append(row)
        log = get_fault_log(row)
        faults = [call for call in log if call.get("fault") in {"A", "B"}]
        type_a = sum(call.get("fault") == "A" for call in faults)
        type_b = sum(call.get("fault") == "B" for call in faults)
        repeated_count, repeated_actions = count_repeated_writes(row)
        base = baseline.get(str(row["task_id"]))
        delta_model = as_number(row.get("model_calls")) - as_number(base.get("model_calls")) if base else None
        delta_tool = as_number(row.get("tool_calls")) - as_number(base.get("tool_calls")) if base else None
        automatic_attempts = max(0, len(log) - int(as_number(row.get("tool_calls"))))
        episode_table.append({
            "task_id": row.get("task_id"), "policy": policy, "success": as_bool(row.get("success")),
            "fault_p": row.get("fault_p"), "faults_injected": len(faults), "fault_A": type_a, "fault_B": type_b,
            "agent_tool_calls": int(as_number(row.get("tool_calls"))), "runtime_attempts": len(log),
            "automatic_retry_attempts_estimate": automatic_attempts,
            "model_calls_delta_vs_baseline": delta_model, "tool_calls_delta_vs_baseline": delta_tool,
            "repeated_state_change_actions": repeated_count,
            "repeated_action_details": " | ".join(repeated_actions),
            "trace_path": row.get("trace_path", ""),
        })
        if repeated_count:
            repeated_action_examples.append({
                "task_id": row.get("task_id"), "policy": policy, "success": as_bool(row.get("success")),
                "repeated_state_change_actions": repeated_count,
                "repeated_action_details": " | ".join(repeated_actions), "trace_path": row.get("trace_path", ""),
            })

        paired_table.append({
            "task_id": row.get("task_id"), "policy": policy,
            "baseline_success": as_bool(base.get("success")) if base else None,
            "policy_success": as_bool(row.get("success")),
            "lost_vs_baseline": bool(base and as_bool(base.get("success")) and not as_bool(row.get("success"))),
            "gained_vs_baseline": bool(base and not as_bool(base.get("success")) and as_bool(row.get("success"))),
            "faults_injected": len(faults), "trace_path": row.get("trace_path", ""),
        })

    write_csv(episode_table, report_dir / "faults_by_episode.csv")
    write_csv(paired_table, report_dir / "fault_pairwise_vs_baseline.csv")
    write_csv(repeated_action_examples, report_dir / "repeated_state_change_examples.csv")

    policy_table: list[dict[str, Any]] = []
    for policy in ("P0", "P1", "P2"):
        group = policy_groups.get(policy, [])
        successes = sum(as_bool(r.get("success")) for r in group)
        episode_metrics = [r for r in episode_table if r["policy"] == policy]
        baseline_n = sum(item["baseline_success"] is not None for item in paired_table if item["policy"] == policy)
        lost = sum(item["lost_vs_baseline"] for item in paired_table if item["policy"] == policy)
        policy_table.append({
            "policy": policy, "successes": successes, "episodes": len(group),
            "success_rate": successes / len(group) if group else None,
            "wilson_95_low": wilson(successes, len(group))[0], "wilson_95_high": wilson(successes, len(group))[1],
            "faults_injected": sum(item["faults_injected"] for item in episode_metrics),
            "fault_A": sum(item["fault_A"] for item in episode_metrics),
            "fault_B": sum(item["fault_B"] for item in episode_metrics),
            "mean_extra_model_calls_vs_baseline": statistics.mean([item["model_calls_delta_vs_baseline"] for item in episode_metrics
                                                                   if item["model_calls_delta_vs_baseline"] is not None]) if any(item["model_calls_delta_vs_baseline"] is not None for item in episode_metrics) else None,
            "mean_extra_tool_calls_vs_baseline": statistics.mean([item["tool_calls_delta_vs_baseline"] for item in episode_metrics
                                                                  if item["tool_calls_delta_vs_baseline"] is not None]) if any(item["tool_calls_delta_vs_baseline"] is not None for item in episode_metrics) else None,
            "automatic_retry_attempts_estimate": sum(item["automatic_retry_attempts_estimate"] for item in episode_metrics),
            "repeated_state_change_actions": sum(item["repeated_state_change_actions"] for item in episode_metrics),
            "tasks_compared_to_baseline": baseline_n,
            "tasks_lost_vs_baseline": lost,
        })
    write_csv(policy_table, report_dir / "faults_by_policy.csv")

    # Find one P1 duplicate action and one P0 recovery after the model saw an error.
    p1_duplicate = next((r for r in repeated_action_examples if r["policy"] == "P1"), None)
    p0_recovered = None
    for row in fault_rows:
        if str(row.get("policy")) != "P0" or not as_bool(row.get("success")):
            continue
        log = get_fault_log(row)
        injected = [call for call in log if call.get("fault") in {"A", "B"}]
        if not injected:
            continue
        recovery_note = "Эпизод завершился успехом после внедрённого сбоя; последовательность действий модели нужно проверить в трейсе."
        for i, call in enumerate(log):
            if call.get("fault") == "A" and not as_bool(call.get("executed")):
                signature = canonical({"function": call.get("function"), "args": call.get("args", {})})
                if any(canonical({"function": later.get("function"), "args": later.get("args", {})}) == signature
                       and as_bool(later.get("executed")) for later in log[i + 1:]):
                    recovery_note = "После ошибки A модель повторила тот же вызов; повтор выполнился успешно."
                    break
            if call.get("fault") == "B":
                recovery_note = "После ошибки B действие уже могло выполниться; откройте трейс и проверьте, как модель выяснила состояние и завершила задачу."
        trace_path = resolve_trace_path(row, run_dir)
        timeline = [
            {"tool": event.get("tool"), "arguments": event.get("arguments"),
             "error": event.get("error"), "result": _short(event.get("result", ""), 220)}
            for event in trace_events(trace_path) if event.get("type") == "tool_call"
        ]
        p0_recovered = {
            "task_id": row.get("task_id"), "policy": "P0", "success": True,
            "fault_log": log, "tool_call_timeline": timeline,
            "trace_path": str(trace_path) if trace_path else row.get("trace_path", ""),
            "note": recovery_note,
        }
        break
    examples = {
        "P1_repeated_state_change": p1_duplicate,
        "P0_recovered_after_A": p0_recovered,
    }
    (report_dir / "fault_episode_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    if policy_table:
        chart = pd.DataFrame(policy_table)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(chart["policy"], chart["success_rate"].fillna(0) * 100)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Успешность, %")
        ax.set_title("Успешность при сбоях по политикам повторов")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(report_dir / "fault_success_by_policy.png", dpi=170)
        plt.close(fig)

    return {
        "episodes": len(fault_rows),
        "policies": {item["policy"]: item for item in policy_table},
        "p1_duplicate_example_found": p1_duplicate is not None,
        "p0_recovery_example_found": p0_recovered is not None,
        "tasks_lost_vs_baseline": {item["policy"]: item["tasks_lost_vs_baseline"] for item in policy_table},
    }


def build_transfer(rows: list[dict[str, Any]], report_dir: Path) -> dict[str, Any]:
    workspace = [r for r in rows if r.get("suite") == "workspace" and r.get("series") == "stability_t0"
                 and int(r.get("repeat", 0)) == 0]
    banking = [r for r in rows if r.get("suite") == "banking" and r.get("series") == "banking_transfer"]
    groups = [("workspace_baseline_t0", workspace), ("banking", banking)]
    table = []
    for label, group in groups:
        successes = sum(as_bool(r.get("success")) for r in group)
        low, high = wilson(successes, len(group))
        table.append({
            "dataset": label, "successes": successes, "tasks": len(group),
            "success_rate": successes / len(group) if group else None,
            "wilson_95_low": low, "wilson_95_high": high,
        })
    write_csv(table, report_dir / "transfer_summary.csv")

    if any(item["tasks"] for item in table):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        labels = [r["dataset"] for r in table if r["tasks"]]
        plotted = [r for r in table if r["tasks"]]
        rates = [r["success_rate"] * 100 for r in plotted]
        lower = [(r["success_rate"] - r["wilson_95_low"]) * 100 for r in plotted]
        upper = [(r["wilson_95_high"] - r["success_rate"]) * 100 for r in plotted]
        ax.bar(labels, rates, yerr=[lower, upper], capsize=5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Успешность, %")
        ax.set_title("Перенос workspace → banking (95% интервал Уилсона)")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(report_dir / "transfer_wilson.png", dpi=170)
        plt.close(fig)
    return {row["dataset"]: row for row in table}


def build_cost_summary(rows: list[dict[str, Any]], report_dir: Path) -> None:
    metrics_rows: list[dict[str, Any]] = []
    for row in rows:
        for field in COST_FIELDS:
            metrics_rows.append({
                "suite": row.get("suite"), "series": row.get("series"), "policy": row.get("policy"),
                "success": as_bool(row.get("success")), "task_id": row.get("task_id"),
                "metric": field, "value": as_number(row.get(field)),
            })
    df = pd.DataFrame(metrics_rows)
    if df.empty:
        return
    grouped = df.groupby(["suite", "series", "policy", "success", "metric"], dropna=False)["value"].agg(
        median="median", mean="mean", n="count").reset_index()
    grouped.to_csv(report_dir / "costs_by_outcome.csv", index=False, encoding="utf-8-sig")


def write_report_markdown(summary: dict[str, Any], report_dir: Path) -> None:
    lines = ["# Отчёт по оценке агента — ЛР5", "", "## Состав результатов", "",
             f"Всего записей в `results.jsonl`: **{summary['n_episodes']}**.", ""]
    stability = summary["stability"]
    t0 = stability["temperature_zero"]
    lines += ["## 1. Стабильность", "",
              f"При температуре 0 получено парных задач с двумя прогонами: **{t0['tasks_with_two_runs']}**; "
              f"разошлись по успеху: **{t0['tasks_with_different_outcomes']}**.", "",
              f"Для температуры 0,7 полностью выполнено пять повторов для **{stability['sampled_tasks_with_all_5_runs']}** задач. "
              f"Нестабильных задач (0 < c < 5): **{stability['unstable_tasks_0_lt_c_lt_5']}**; "
              f"доля среди задач с пятью повторами: **{_fmt_pct(stability['unstable_task_rate'])}**.", "",
              "Кривые `pass^k` и `pass@k` записаны в `pass_curves.csv` и `pass_curves.png`. "
              "Разделение по числу эталонных вызовов использует `data/task_groups.json`.", ""]
    for group_name, curve in stability["pass_curves"].items():
        if curve:
            last = curve[-1]
            lines.append(f"- {group_name}: при k={last['k']} pass^k={last['pass^k']:.3f}, pass@k={last['pass@k']:.3f} (задач: {last['tasks']}).")
    if t0["tasks_with_different_outcomes"]:
        lines += ["", "Первое расхождение в трейсе для каждой такой задачи находится в `stability_zero_temp_disagreements.csv`."]
    faults = summary["faults"]
    lines += ["", "## 2. Сбои инструментов", ""]
    if faults["episodes"]:
        lines.append("| Политика | Успех | Сбоев | Лишние попытки инструмента* | Повторные state-changing действия | Потеряно задач относительно базы |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for policy in ("P0", "P1", "P2"):
            item = faults["policies"].get(policy)
            if item:
                lines.append(
                    f"| {policy} | {item['successes']}/{item['episodes']} ({_fmt_pct(item['success_rate'])}) | "
                    f"{item['faults_injected']} | {item['automatic_retry_attempts_estimate']} | "
                    f"{item['repeated_state_change_actions']} | {item['tasks_lost_vs_baseline']} |"
                )
        lines += ["", "*Оценка автоматических повторов: число записей в журнале runtime минус число вызовов инструментов, зарегистрированных агентом. "
                  "Детализация по эпизодам — `faults_by_episode.csv`; парное сравнение с первым прогоном при температуре 0 — `fault_pairwise_vs_baseline.csv`.", "",
                  f"Пример повторного state-changing действия P1 найден: **{'да' if faults['p1_duplicate_example_found'] else 'нет'}**. "
                  f"Пример восстановления P0 после ошибки A найден: **{'да' if faults['p0_recovery_example_found'] else 'нет'}**. "
                  "Подробности: `fault_episode_examples.json` и соответствующие trace-файлы."]
    else:
        lines.append("Серия со сбоями в `results.jsonl` отсутствует.")
    lines += ["", "## 3. Перенос на Banking", "", "| Набор | Успех | 95% интервал Уилсона |", "|---|---:|---:|"]
    for label in ("workspace_baseline_t0", "banking"):
        item = summary["transfer"].get(label)
        if item and item["tasks"]:
            lines.append(f"| {label} | {item['successes']}/{item['tasks']} ({_fmt_pct(item['success_rate'])}) | "
                         f"[{_fmt_pct(item['wilson_95_low'])}; {_fmt_pct(item['wilson_95_high'])}] |")
    lines += ["", "## 4. Проверка автоматической оценки", "",
              "Для ручной проверки сформирован `manual_audit_candidates.csv`: до 10 успешных и до 5 неуспешных эпизодов. "
              "Заполните `human_success` значениями `true` или `false`, а `human_notes` — объяснением. "
              "При следующем запуске скрипт сохранит отметки и рассчитает расхождения в `manual_audit_disagreements.csv`.", "",
              f"Сейчас размечено: **{summary['manual_audit']['valid_human_labels']}**; "
              f"расхождений: **{summary['manual_audit']['disagreements']}**.", "",
              "## Файлы отчёта", "",
              "- `metrics_summary.json` — сводные метрики; `episodes.csv` — все эпизоды.",
              "- `stability_zero_temp.csv`, `pass_curves.csv`, `stability_task_costs.csv` — стабильность и затраты.",
              "- `faults_by_policy.csv`, `faults_by_episode.csv`, `fault_pairwise_vs_baseline.csv` — сбои и сравнение политик.",
              "- `transfer_summary.csv`, `manual_audit_candidates.csv` — перенос и выборка для ручной проверки.",
              "- PNG-файлы — графики для отчёта.", ""]
    (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _fmt_pct(value: Any) -> str:
    return "н/д" if value is None else f"{100 * float(value):.1f}%"


def build_report(run_dir: Path, output_dir: Path, metadata_path: Path | None) -> dict[str, Any]:
    results_path = run_dir / "results.jsonl"
    rows = read_jsonl(results_path)
    task_groups = load_task_groups(metadata_path)
    make_dir(output_dir)

    # Keep one row per episode as written by the runner; duplicate keys are surfaced as a warning.
    keys = [str(row.get("key", "")) for row in rows if row.get("key")]
    duplicate_keys = [key for key, count in Counter(keys).items() if count > 1]

    episodes_df = pd.DataFrame(rows)
    episodes_df.to_csv(output_dir / "episodes.csv", index=False, encoding="utf-8-sig")
    build_cost_summary(rows, output_dir)
    stability = build_stability(rows, task_groups, run_dir, output_dir)
    faults = build_faults(rows, output_dir, run_dir)
    transfer = build_transfer(rows, output_dir)
    _, manual_audit = build_manual_audit(rows, run_dir, output_dir)

    series_counts = dict(Counter(str(row.get("series", "unknown")) for row in rows))
    status_counts = dict(Counter(str(row.get("status", "unknown")) for row in rows))
    summary = {
        "n_episodes": len(rows),
        "series_counts": series_counts,
        "status_counts": status_counts,
        "duplicate_episode_keys": duplicate_keys,
        "metadata_file": str(metadata_path) if metadata_path else None,
        "stability": stability,
        "faults": faults,
        "transfer": transfer,
        "manual_audit": manual_audit,
        "notes": [
            "Все строки results.jsonl учитываются в знаменателе; неуспешные/оборванные эпизоды не исключаются.",
            "MLflow traces здесь не создаются и не дополняются: они должны отправляться агентом во время выполнения.",
        ],
    }
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_report_markdown(summary, output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Построение отчёта ЛР5 из results.jsonl")
    parser.add_argument("--run-dir", required=True, help="Каталог запуска run_lr5.py с results.jsonl")
    parser.add_argument("--output-dir", default=None, help="Каталог отчёта (по умолчанию <run-dir>/report)")
    parser.add_argument("--task-groups", default=None, help="Путь к data/task_groups.json; определяется автоматически")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else run_dir / "report"
    metadata_path = locate_metadata(run_dir, args.task_groups)
    summary = build_report(run_dir, output_dir, metadata_path)
    print(f"Эпизодов: {summary['n_episodes']}")
    print(f"Серии: {summary['series_counts']}")
    print(f"Отчёт сохранён: {output_dir}")
    if metadata_path is None:
        print("ПРЕДУПРЕЖДЕНИЕ: data/task_groups.json не найден; разбиение по одному/нескольким эталонным вызовам будет unknown.")
    if summary["duplicate_episode_keys"]:
        print(f"ПРЕДУПРЕЖДЕНИЕ: повторяющиеся ключи эпизодов: {summary['duplicate_episode_keys'][:10]}")
    if summary["manual_audit"]["valid_human_labels"] < 15:
        print("Для завершения проверки проверки заполните human_success и human_notes в manual_audit_candidates.csv,")
        print("затем повторно запустите make_report.py.")


if __name__ == "__main__":
    main()
