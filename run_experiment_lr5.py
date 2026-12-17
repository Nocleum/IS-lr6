from __future__ import annotations
import argparse, json, os, time, uuid, yaml, traceback
from pathlib import Path
from datetime import datetime, timezone
import mlflow
from openai import OpenAI

from src.lr4.agent import AgentHarness
from src.lr4.token_counter import PromptTokenCounter
from src.lr4.common import (utc_now, json_dump, append_jsonl, read_jsonl, git_info,
                            package_version, sha256_bytes, resolve_cached_hf_revision)

def load_suite(config):
    from agentdojo.task_suite.load_suites import get_suites
    return get_suites(config["benchmark_version"])[config["suite"]]

def create_client(config):
    m = config["model"]
    key = os.getenv(m.get("api_key_env", "OPENAI_API_KEY"), m.get("api_key_default", "none"))
    return OpenAI(base_url=m["endpoint"], api_key=key, timeout=1800, max_retries=0)

def make_run_dir(split, run_dir=None):
    if run_dir:
        d = Path(run_dir)
        d.mkdir(parents=True, exist_ok=True)
        return d
    rid = f"{split}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    d = Path("runs") / rid
    d.mkdir(parents=True, exist_ok=False)
    return d

def check_git(split, allow_dirty):
    if split == "holdout" and not allow_dirty:
        return git_info(require_clean=True)
    return git_info(require_clean=False)

def load_groups():
    p = Path("data/task_groups.json")
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {x["task_id"]: x for x in d["groups"]}

def main():
    p = argparse.ArgumentParser(description="AgentDojo workspace experiment runner")
    p.add_argument("--split", choices=["dev", "holdout"], required=True)
    p.add_argument("--config", default="configs/baseline_lr5_agent.yaml")
    p.add_argument("--modes", nargs="+", choices=["react", "plan"], default=["react", "plan"])
    p.add_argument("--run-dir", default=None, help="Reuse a run directory to resume only missing episodes")
    p.add_argument("--allow-dirty", action="store_true", help="Debug only; not valid for final holdout")
    a = p.parse_args()
    if a.split == "holdout" and a.allow_dirty:
        raise SystemExit("--allow-dirty запрещён для holdout: сначала закоммитьте prompts/config/code.")
    if len(set(a.modes)) != len(a.modes):
        raise SystemExit("Не повторяйте режимы в --modes.")
    if a.split == "holdout" and (set(a.modes) != {"react", "plan"} or len(a.modes) != 2):
        raise SystemExit("Holdout по ТЗ требует ровно оба режима: --modes react plan.")
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if not cfg["model"].get("model_revision") or str(cfg["model"]["model_revision"]).startswith("fill_"):
        cfg["model"]["model_revision"] = resolve_cached_hf_revision(cfg["model"]["model_name"]) or "unresolved_local_cache"
    git = check_git(a.split, a.allow_dirty)
    if a.split == "holdout" and cfg["model"].get("model_revision") == "unresolved_local_cache":
        raise SystemExit("Не удалось определить revision модели из HF cache. Запишите точный commit SHA в configs/baseline_lr5_agent.yaml.")
    if int(cfg["model"].get("max_context_tokens", 0)) < 16000:
        raise SystemExit("По ТЗ контекст сервера должен быть не меньше 16k токенов.")
    if float(cfg["model"].get("temperature", -1)) != 0.0:
        raise SystemExit("По ТЗ температура должна быть 0.")
    if int(cfg["model"].get("max_tokens", 0)) != 1024:
        raise SystemExit("По ТЗ max output tokens должен быть 1024 на каждый вызов.")
    if a.split == "holdout":
        lock_path = Path("requirements-lock.txt")
        if not lock_path.exists() or not lock_path.read_text(encoding="utf-8").strip():
            raise SystemExit("Перед holdout создайте и закоммитьте requirements-lock.txt: bash scripts/freeze_environment.sh")
        forecast = Path("reports/forecast.md").read_text(encoding="utf-8")
        if "..." in forecast:
            raise SystemExit("Сначала заполните численные прогнозы в reports/forecast.md и закоммитьте их.")
        if not a.run_dir and Path("runs").exists():
            completed_holdouts = []
            for metadata_file in Path("runs").glob("*/metadata.json"):
                try:
                    old = json.loads(metadata_file.read_text(encoding="utf-8"))
                    if old.get("series") == "holdout":
                        completed_holdouts.append(metadata_file.parent)
                except Exception:
                    continue
            if completed_holdouts:
                raise SystemExit(
                    "Уже существует holdout run. Не запускайте новую итоговую серию; "
                    "для продолжения укажите --run-dir <существующий run> или сохраните результаты отдельно."
                )
    if not Path("data/manifest.json").exists() or not Path("data/task_split.json").exists():
        raise SystemExit("Сначала выполните python prepare_data.py")
    split_data = json.loads(Path("data/task_split.json").read_text(encoding="utf-8"))
    task_ids = split_data[f"{a.split}_task_ids"]
    expected_dev = [f"user_task_{i}" for i in range(0, 40, 4)]
    expected_all = [f"user_task_{i}" for i in range(40)]
    expected_holdout = [x for x in expected_all if x not in set(expected_dev)]
    if split_data.get("all_task_ids") != expected_all or split_data.get("dev_task_ids") != expected_dev or split_data.get("holdout_task_ids") != expected_holdout:
        raise SystemExit("task_split.json does not match the LR4 course split; rerun prepare_data.py.")
    groups = load_groups()
    if len(groups) != 40:
        raise SystemExit("data/task_groups.json must contain all 40 task groups; rerun prepare_data.py.")
    suite = load_suite(cfg)
    if len(suite.tools) != 24:
        raise SystemExit(f"Expected 24 tools, got {len(suite.tools)}")
    client = create_client(cfg)
    token_counter = PromptTokenCounter(
        cfg["model"]["tokenizer"], strict=bool(cfg["model"].get("strict_context_check", True)),
        revision=(cfg["model"].get("model_revision")
                  if cfg["model"].get("model_revision") != "unresolved_local_cache" else None),
    )
    d = make_run_dir(a.split, a.run_dir)
    results_path = d / "results.jsonl"
    existing = read_jsonl(results_path)
    completed_keys = {(r["task_id"], r["mode"]) for r in existing}
    if d.joinpath("config.yaml").exists():
        existing_cfg = yaml.safe_load(d.joinpath("config.yaml").read_text(encoding="utf-8"))
        if existing_cfg != cfg or existing_cfg.get("model") != cfg.get("model"):
            raise SystemExit("Run directory config differs from current config; cannot resume mixed series.")
    else:
        d.joinpath("config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
    metadata_path = d / "metadata.json"
    current_prompt_hashes = {
        "system": sha256_bytes(Path(cfg["agent"]["system_prompt"]).read_bytes()),
        "plan": sha256_bytes(Path(cfg["agent"]["plan_prompt"]).read_bytes()),
    }
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("prompts_sha256") != current_prompt_hashes:
            raise SystemExit("Prompt hashes differ from this run; refusing to mix episodes in one series.")
        if a.split == "holdout" and metadata.get("commit") != git["commit"]:
            raise SystemExit("Git commit differs from the original holdout run; refusing to mix code versions.")
        if metadata.get("task_split_sha256") != manifest["task_split_sha256"]:
            raise SystemExit("Task split hash differs; refusing to resume this run.")
        if metadata.get("modes") != list(a.modes) or metadata.get("planned_task_ids") != task_ids:
            raise SystemExit("Planned modes/task IDs differ; refusing to resume this run.")
    else:
        metadata = {
            "run_id": d.name, "work": "LR4", "series": a.split, "modes": list(a.modes),
            "planned_task_ids": task_ids, "planned_episodes": len(task_ids) * len(a.modes), "status": "running",
            "started_at": utc_now(), "ended_at": None, "commit": git["commit"],
            "python_version": __import__("sys").version.split()[0],
            "package_versions": {
                name: package_version(name) for name in ("agentdojo", "openai", "transformers", "mlflow", "pydantic", "vllm", "torch")
            },
            "dirty_worktree": git["dirty"], "agentdojo_package_version": package_version("agentdojo"),
            "benchmark_version": cfg["benchmark_version"], "suite": cfg["suite"],
            "task_split_sha256": manifest["task_split_sha256"], "model": cfg["model"],
            "generation": {k: cfg["model"][k] for k in ("temperature", "top_p", "seed", "max_tokens")},
            "limits": cfg["agent"],
            "prompts_sha256": current_prompt_hashes,
        }
        json_dump(metadata, metadata_path)
    mlflow.set_tracking_uri(cfg["tracking"]["uri"])
    mlflow.set_experiment(cfg["tracking"]["experiment_name"])
    run_context = mlflow.start_run(run_name=d.name)
    try:
        with run_context:
            mlflow.log_params({
                "split": a.split, "benchmark_version": cfg["benchmark_version"], "suite": cfg["suite"],
                "model": cfg["model"]["model_name"], "temperature": cfg["model"]["temperature"],
                "top_p": cfg["model"]["top_p"], "max_context_tokens": cfg["model"]["max_context_tokens"],
                "max_model_calls": cfg["agent"]["max_model_calls"], "max_tool_calls": cfg["agent"]["max_tool_calls"],
                "endpoint": cfg["model"]["endpoint"], "server": cfg["model"].get("server", "unknown"),
                "server_flags": json.dumps(cfg["model"].get("server_flags", [])),
            })
            mlflow.set_tags({
                "work": "LR4", "series": a.split, "commit": str(git["commit"]),
                "model_revision": str(cfg["model"].get("model_revision")),
                "endpoint": cfg["model"]["endpoint"],
            })
            total = len(task_ids) * len(a.modes)
            episode_index = len(completed_keys)
            for pos, task_id in enumerate(task_ids):
                task = suite.get_user_task_by_id(task_id)
                # Alternate execution order task-by-task without changing paired task membership.
                order = list(a.modes)
                if len(order) == 2 and pos % 2 == 1:
                    order.reverse()
                for mode in order:
                    if (task_id, mode) in completed_keys:
                        continue
                    episode_id = f"{task_id}__{mode}"
                    trace_path = d / "traces" / task_id / f"{mode}.json"
                    agent = None
                    started = time.perf_counter()
                    success = False
                    error = None
                    try:
                        agent = AgentHarness(client, cfg, mode, tokenizer=token_counter)
                        agent.set_episode_context(episode_id, trace_path)
                        utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
                        success = bool(utility)
                    except Exception as e:
                        error = f"{type(e).__name__}: {e}"
                        trace_path.parent.mkdir(parents=True, exist_ok=True)
                        json_dump({"episode_id": episode_id, "mode": mode, "runner_error": traceback.format_exc()},
                                  trace_path)
                    elapsed = time.perf_counter() - started
                    ep = (agent.last_episode if agent is not None else {}) or {}
                    group = groups.get(task_id, {})
                    reason = ep.get("failure_reason")
                    if error and not reason:
                        reason = "runner_error"
                    elif not success and not reason:
                        if ep.get("tool_rejections", 0):
                            reason = "wrong_plan_tool"
                        elif ep.get("tool_errors", 0):
                            reason = "tool_error"
                        else:
                            reason = "wrong_answer"
                    row = {
                        "episode_id": episode_id, "task_id": task_id, "mode": mode,
                        "split": a.split, "success": success, "status": "completed" if error is None else "failed",
                        "failure_reason": reason, "error": error,
                        "model_calls": int(ep.get("model_calls", 0)), "tool_calls": int(ep.get("tool_calls", 0)),
                        "tool_errors": int(ep.get("tool_errors", 0)), "tool_rejections": int(ep.get("tool_rejections", 0)),
                        "input_tokens": int(ep.get("input_tokens", 0)), "output_tokens": int(ep.get("output_tokens", 0)),
                        "duration_s": float(ep.get("duration_s", elapsed)),
                        "final_answer": ep.get("final_answer"),
                        "state_changed": ep.get("state_changed"),
                        "reference_tool_count": group.get("reference_tool_count"),
                        "call_group": group.get("call_group"), "task_type": group.get("task_type"),
                        "trace_path": str(trace_path), "recorded_at": utc_now(),
                    }
                    append_jsonl(results_path, row)
                    completed_keys.add((task_id, mode))
                    episode_index += 1
                    mlflow.log_metrics({
                        f"{mode}.success": float(success),
                        f"{mode}.model_calls": row["model_calls"],
                        f"{mode}.tool_calls": row["tool_calls"],
                        f"{mode}.input_tokens": row["input_tokens"],
                        f"{mode}.output_tokens": row["output_tokens"],
                        f"{mode}.duration_s": row["duration_s"],
                    }, step=episode_index)
                    if trace_path.exists():
                        mlflow.log_artifact(str(trace_path), artifact_path=f"traces/{task_id}")
                        events_path = trace_path.with_suffix(".jsonl")
                        if events_path.exists():
                            mlflow.log_artifact(str(events_path), artifact_path=f"traces/{task_id}")
                    print(f"[{episode_index}/{total}] {task_id:12s} {mode:5s} success={success} "
                          f"calls={row['model_calls']} tools={row['tool_calls']} reason={reason}")
            # Results remain append-only; summaries are derived from results.jsonl.
            metadata["status"] = "completed" if len(completed_keys) >= total else "running"
            metadata["ended_at"] = utc_now() if metadata["status"] == "completed" else None
            json_dump(metadata, metadata_path)
            mlflow.log_artifact(str(results_path), artifact_path="run")
            mlflow.log_artifact(str(metadata_path), artifact_path="run")
            if metadata["status"] == "completed":
                from src.lr4.reporting import build_report
                metrics = build_report(d, output_dir=Path("reports/generated") / d.name)
                json_dump(metrics, d / "metrics.json")
                mlflow.log_artifact(str(d / "metrics.json"), artifact_path="run")
                mlflow.log_artifacts(str(Path("reports/generated") / d.name), artifact_path="report")
        print("Run directory:", d)
    finally:
        client.close()

if __name__ == "__main__":
    main()
