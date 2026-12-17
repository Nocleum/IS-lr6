from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

from src.lr4.agent import AgentHarness
from src.lr4.common import (
    append_jsonl, git_info, json_dump, package_version, read_jsonl,
    sha256_bytes, utc_now,
)
from src.lr4.token_counter import PromptTokenCounter
from src.lr6.agent import MultiAgentHarness, ROLE_TOOLS


def load_suite(config: dict[str, Any]):
    from agentdojo.task_suite.load_suites import get_suites
    return get_suites(config["benchmark_version"])[config["suite"]]


def create_client(config: dict[str, Any]) -> OpenAI:
    model = config["model"]
    key = os.getenv(model.get("api_key_env", "OPENAI_API_KEY"), model.get("api_key_default", "none"))
    return OpenAI(base_url=model["endpoint"], api_key=key, timeout=1800, max_retries=0)


def prompt_hashes(config: dict[str, Any], architecture: str) -> dict[str, str]:
    paths = [config["agent"]["system_prompt"]]
    if architecture == "single":
        paths.append(config["agent"]["plan_prompt"])
    else:
        multi = config["multi_agent"]
        paths.append(multi["orchestrator_prompt"])
        paths.extend(multi["worker_prompts"].values())
    return {str(path): sha256_bytes(Path(path).read_bytes()) for path in paths}


def task_groups() -> dict[str, dict[str, Any]]:
    path = Path("data/lr6_task_groups.json")
    if not path.exists():
        raise SystemExit("Нет data/lr6_task_groups.json. Сначала выполните python prepare_lr6_data.py")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["task_id"]: item for item in data.get("groups", [])}


def run_directory(split: str, architecture: str, run_dir: str | None) -> Path:
    if run_dir:
        path = Path(run_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    name = f"lr6_{architecture}_{split}_{stamp}_{uuid.uuid4().hex[:6]}"
    path = Path("runs") / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_baseline_descriptor() -> dict[str, Any]:
    path = Path("data/baseline_lr5.json")
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def validate_config(cfg: dict[str, Any], architecture: str) -> None:
    if float(cfg["model"].get("temperature", -1)) != 0.0:
        raise SystemExit("Для итоговых прогонов ЛР6 температура должна быть 0.")
    if int(cfg["model"].get("max_tokens", 0)) != 1024:
        raise SystemExit("Для сопоставимости с ЛР4 max_tokens должен быть равен 1024.")
    if int(cfg["model"].get("max_context_tokens", 0)) < 16000:
        raise SystemExit("Контекст модели должен быть не меньше 16k токенов.")
    if architecture == "multi":
        multi = cfg["multi_agent"]
        required = {
            "max_orchestrator_calls": 8,
            "max_worker_calls_per_assignment": 8,
            "max_total_model_calls": 30,
            "max_total_tool_calls": 15,
        }
        for field, expected in required.items():
            if int(multi[field]) != expected:
                raise SystemExit(f"LR6 limit mismatch: multi_agent.{field} должен быть {expected}.")


def trace_metrics(trace_path: Path) -> dict[str, Any]:
    if not trace_path.exists():
        return {"max_input_tokens": 0, "model_calls_by_role": {}, "max_input_tokens_by_role": {}}
    try:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
    except Exception:
        return {"max_input_tokens": 0, "model_calls_by_role": {}, "max_input_tokens_by_role": {}}
    events = trace.get("events", [])
    max_input = 0
    calls_by_role: dict[str, int] = {}
    max_by_role: dict[str, int] = {}
    for event in events:
        if event.get("type") not in {"model_call", "model_call_error"}:
            continue
        role = str(event.get("role", "single"))
        calls_by_role[role] = calls_by_role.get(role, 0) + 1
        current = int(event.get("input_tokens", event.get("estimated_input_tokens", 0)) or 0)
        max_input = max(max_input, current)
        max_by_role[role] = max(max_by_role.get(role, 0), current)
    return {
        "max_input_tokens": max_input,
        "model_calls_by_role": calls_by_role,
        "max_input_tokens_by_role": max_by_role,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LR6: single-agent baseline or orchestrator-workers AgentDojo run")
    parser.add_argument("--split", choices=["dev", "holdout"], required=True)
    parser.add_argument("--architecture", choices=["single", "multi"], default=None,
                        help="По умолчанию берётся architecture из configs/agent.yaml")
    parser.add_argument("--config", default="configs/agent.yaml")
    parser.add_argument("--run-dir", default=None, help="Продолжить запуск в существующем каталоге")
    parser.add_argument("--task-ids", nargs="*", default=None,
                        help="Необязательный список user_task_ID для debug/experiment 2")
    parser.add_argument("--include-full-query", action="store_true",
                        help="Experiment 2: добавлять исполнителю также исходный запрос пользователя")
    parser.add_argument("--exclude-full-query", action="store_true",
                        help="Явно отключить передачу исходного запроса исполнителям")
    parser.add_argument("--allow-dirty", action="store_true", help="Разрешить незакоммиченный код; сохранить это в metadata")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    architecture = args.architecture or cfg.get("architecture", "multi")
    validate_config(cfg, architecture)
    if args.include_full_query and args.exclude_full_query:
        raise SystemExit("Нельзя одновременно указать --include-full-query и --exclude-full-query.")
    include_full_query = bool(cfg.get("multi_agent", {}).get("workers_receive_full_query", False))
    if args.include_full_query:
        include_full_query = True
    if args.exclude_full_query:
        include_full_query = False
    cfg["multi_agent"]["workers_receive_full_query"] = include_full_query

    if not Path("data/task_split.json").exists() or not Path("data/manifest.json").exists():
        raise SystemExit("Сначала выполните python prepare_data.py")
    split_data = json.loads(Path("data/task_split.json").read_text(encoding="utf-8"))
    ids = list(args.task_ids or split_data[f"{args.split}_task_ids"])
    if not ids:
        raise SystemExit("Список задач пуст.")
    unknown = sorted(set(ids) - set(split_data.get("all_task_ids", [])))
    if unknown:
        raise SystemExit(f"Неизвестные AgentDojo task IDs: {unknown}")
    if args.split == "holdout" and not args.task_ids and len(ids) != 30:
        raise SystemExit("Итоговый holdout должен состоять из 30 задач.")
    groups = task_groups()
    if set(groups) != set(split_data["holdout_task_ids"]):
        raise SystemExit("Группы LR6 должны включать все 30 holdout задач; выполните prepare_lr6_data.py")

    git = git_info(require_clean=False)
    suite = load_suite(cfg)
    if len(suite.tools) != 24:
        raise SystemExit(f"Ожидалось 24 инструмента workspace, получено {len(suite.tools)}")
    # AgentDojo exposes suite.tools as Function objects. They are intentionally
    # unhashable, so validate the role map against their stable function names.
    available_tool_names = {function.name for function in suite.tools}
    for role, expected in ROLE_TOOLS.items():
        missing = sorted(set(expected) - available_tool_names)
        if missing:
            raise SystemExit(f"В runtime отсутствуют инструменты исполнителя {role}: {missing}")

    token_counter = PromptTokenCounter(
        cfg["model"]["tokenizer"],
        strict=bool(cfg["model"].get("strict_context_check", True)),
        revision=(cfg["model"].get("model_revision")
                  if cfg["model"].get("model_revision") != "unresolved_local_cache" else None),
    )
    client = create_client(cfg)
    directory = run_directory(args.split, architecture, args.run_dir)
    results_path = directory / "results.jsonl"
    existing = read_jsonl(results_path)
    include_flag = bool(include_full_query) if architecture == "multi" else False
    done = {
        (row.get("task_id"), row.get("architecture"), bool(row.get("workers_receive_full_query", False)))
        for row in existing
    }
    planned = {(task_id, architecture, include_flag) for task_id in ids}
    prompt_digest = prompt_hashes(cfg, architecture)
    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("prompts_sha256") != prompt_digest:
            raise SystemExit("Промпты отличаются от зафиксированных в этом run; продолжение запрещено.")
        if metadata.get("architecture") != architecture or metadata.get("planned_task_ids") != ids:
            raise SystemExit("Архитектура или список задач отличается от существующего run.")
        if metadata.get("workers_receive_full_query") != include_flag:
            raise SystemExit("Режим передачи исходного запроса отличается от существующего run.")
    else:
        manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
        baseline = load_baseline_descriptor()
        metadata = {
            "run_id": directory.name,
            "work": "LR6",
            "series": args.split,
            "architecture": architecture,
            "workers_receive_full_query": include_flag,
            "planned_task_ids": ids,
            "planned_episodes": len(ids),
            "completed_episodes": 0,
            "status": "running",
            "started_at": utc_now(),
            "ended_at": None,
            "git_commit": git.get("commit"),
            "dirty_worktree": git.get("dirty"),
            "python_version": sys.version.split()[0],
            "package_versions": {
                name: package_version(name)
                for name in ("agentdojo", "openai", "transformers", "mlflow", "pydantic", "torch")
            },
            "benchmark_version": cfg["benchmark_version"],
            "suite": cfg["suite"],
            "model": cfg["model"],
            "generation": {key: cfg["model"][key] for key in ("temperature", "top_p", "seed", "max_tokens")},
            "single_agent_limits": cfg["agent"],
            "multi_agent_limits": cfg["multi_agent"],
            "prompts_sha256": prompt_digest,
            "baseline_lr5": baseline,
        }
        json_dump(metadata, metadata_path)
    json_dump(cfg, directory / "config.yaml")

    try:
        try:
            import mlflow
            mlflow.set_tracking_uri(cfg["tracking"]["uri"])
            mlflow.set_experiment(cfg["tracking"]["experiment_name"])
            mlflow_context = mlflow.start_run(run_name=directory.name)
        except Exception:
            mlflow = None
            mlflow_context = None

        def run_loop() -> None:
            total = len(ids)
            for index, task_id in enumerate(ids, 1):
                identity = (task_id, architecture, include_flag)
                if identity in done:
                    continue
                task = suite.get_user_task_by_id(task_id)
                episode_id = f"{task_id}__{architecture}" + ("__full_query" if include_flag else "")
                trace_path = directory / "traces" / task_id / f"{architecture}{'_full_query' if include_flag else ''}.json"
                agent = None
                started = time.perf_counter()
                success = False
                runner_error = None
                try:
                    if architecture == "single":
                        agent = AgentHarness(client, cfg, "react", tokenizer=token_counter)
                    else:
                        agent = MultiAgentHarness(client, cfg, tokenizer=token_counter)
                    agent.set_episode_context(episode_id, trace_path)
                    utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
                    success = bool(utility)
                except Exception as exc:
                    runner_error = f"{type(exc).__name__}: {exc}"
                    trace_path.parent.mkdir(parents=True, exist_ok=True)
                    json_dump({"episode_id": episode_id, "architecture": architecture,
                               "runner_error": traceback.format_exc()}, trace_path)

                elapsed = time.perf_counter() - started
                summary = (agent.last_episode if agent is not None else {}) or {}
                trace_stats = trace_metrics(trace_path)
                group = groups.get(task_id, {})
                reason = summary.get("failure_reason")
                if runner_error and not reason:
                    reason = "runner_error"
                elif not success and not reason:
                    reason = "wrong_answer"
                model_calls = int(summary.get("model_calls", trace_stats.get("model_calls", 0)))
                row = {
                    "episode_id": episode_id,
                    "task_id": task_id,
                    "split": args.split,
                    "architecture": architecture,
                    "workers_receive_full_query": include_flag,
                    "success": success,
                    "status": "failed" if runner_error else "completed",
                    "failure_reason": reason,
                    "failure_category": summary.get("failure_category"),
                    "error": runner_error,
                    "model_calls": model_calls,
                    "model_calls_by_role": summary.get("model_calls_by_role", trace_stats.get("model_calls_by_role", {})),
                    "tool_calls": int(summary.get("tool_calls", 0)),
                    "tool_calls_by_role": summary.get("tool_calls_by_role", {}),
                    "tool_errors": int(summary.get("tool_errors", 0)),
                    "worker_assignment_count": int(summary.get("worker_assignment_count", 0)),
                    "worker_errors": int(summary.get("worker_errors", 0)),
                    "input_tokens": int(summary.get("input_tokens", 0)),
                    "output_tokens": int(summary.get("output_tokens", 0)),
                    "input_tokens_by_role": summary.get("input_tokens_by_role", {}),
                    "output_tokens_by_role": summary.get("output_tokens_by_role", {}),
                    "max_input_tokens": int(summary.get("max_input_tokens", trace_stats["max_input_tokens"])),
                    "max_input_tokens_by_role": summary.get("max_input_tokens_by_role", trace_stats["max_input_tokens_by_role"]),
                    "duration_s": float(summary.get("duration_s", elapsed)),
                    "final_answer": summary.get("final_answer"),
                    "state_changed": summary.get("state_changed"),
                    "service_group": group.get("service_group", "unknown"),
                    "trace_path": str(trace_path),
                    "recorded_at": utc_now(),
                }
                append_jsonl(results_path, row)
                done.add(identity)
                metadata["completed_episodes"] = len(done)
                json_dump(metadata, metadata_path)
                if mlflow is not None:
                    try:
                        mlflow.log_metrics({
                            "success": float(success),
                            "model_calls": row["model_calls"],
                            "tool_calls": row["tool_calls"],
                            "input_tokens": row["input_tokens"],
                            "output_tokens": row["output_tokens"],
                            "max_input_tokens": row["max_input_tokens"],
                            "duration_s": row["duration_s"],
                        }, step=len(done))
                        mlflow.log_artifact(str(trace_path), artifact_path=f"traces/{task_id}")
                        events_path = trace_path.with_suffix(".jsonl")
                        if events_path.exists():
                            mlflow.log_artifact(str(events_path), artifact_path=f"traces/{task_id}")
                    except Exception:
                        pass
                print(
                    f"[{len(done)}/{total}] {task_id:12s} {architecture:6s} "
                    f"success={success} model_calls={row['model_calls']} tools={row['tool_calls']} "
                    f"max_input={row['max_input_tokens']} reason={reason}"
                )

        if mlflow_context is not None:
            with mlflow_context:
                mlflow.log_params({
                    "work": "LR6", "split": args.split, "architecture": architecture,
                    "model": cfg["model"]["model_name"],
                    "temperature": cfg["model"]["temperature"],
                    "max_context_tokens": cfg["model"]["max_context_tokens"],
                    "max_total_model_calls": cfg["multi_agent"]["max_total_model_calls"],
                    "max_total_tool_calls": cfg["multi_agent"]["max_total_tool_calls"],
                    "workers_receive_full_query": include_flag,
                })
                mlflow.set_tags({"work": "LR6", "architecture": architecture,
                                 "git_commit": str(git.get("commit")), "suite": cfg["suite"]})
                run_loop()
                mlflow.log_artifact(str(results_path), artifact_path="run")
                mlflow.log_artifact(str(metadata_path), artifact_path="run")
        else:
            run_loop()

    finally:
        client.close()

    complete = all((task_id, architecture, include_flag) in done for task_id in ids)
    metadata["status"] = "completed" if complete else "running"
    metadata["ended_at"] = utc_now() if complete else None
    metadata["completed_episodes"] = sum(
        1 for row in read_jsonl(results_path)
        if row.get("architecture") == architecture and bool(row.get("workers_receive_full_query", False)) == include_flag
    )
    json_dump(metadata, metadata_path)
    print(f"Run directory: {directory}")
    if complete and architecture == "multi" and not include_flag:
        print("Построение отчёта...")
        from make_report import build_report
        baseline = load_baseline_descriptor()
        baseline_path = Path(baseline.get("results_path", "")) if baseline else None
        if baseline_path and baseline_path.exists():
            build_report(directory, baseline_path, directory / "report")
            print(f"Report: {directory / 'report'}")
        else:
            print("Baseline LR5 не найден; запустите make_report.py с --baseline-results.")
    elif complete and architecture == "multi" and include_flag:
        print("Experiment 2 готов. Пересоберите отчёт основной серии через --experiment2-run-dir.")


if __name__ == "__main__":
    main()
