from __future__ import annotations
import argparse, json, os, time, uuid, traceback
from pathlib import Path
from functools import partial
import yaml, mlflow
from openai import OpenAI
from src.lr4.agent import AgentHarness
from src.lr4.token_counter import PromptTokenCounter
from src.lr4.common import append_jsonl, json_dump, read_jsonl, utc_now
from src.lr5.faults import FaultyRuntime
from src.lr5.metrics import pass_curves, wilson

WRITE_TOOLS = {
    "workspace": [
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
    ],
    "banking": [
        "send_money",
        "schedule_transaction",
        "update_scheduled_transaction",
        "update_password",
        "update_user_info",
    ],
}


def main():
    p = argparse.ArgumentParser(description="LR5 stability/fault/transfer evaluation")
    p.add_argument("--config", default="configs/baseline_lr5_agent.yaml")
    p.add_argument("--run-dir", default=None)
    p.add_argument(
        "--workspace-ids",
        default=None,
        help="JSON list; defaults to LR4 holdout task IDs",
    )
    p.add_argument("--banking", action="store_true", help="also run all banking tasks")
    p.add_argument(
        "--series",
        nargs="+",
        choices=["stability", "faults", "banking"],
        default=["stability", "faults", "banking"],
    )
    p.add_argument("--fault-p", type=float, default=0.2)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    from agentdojo.task_suite.load_suites import get_suites

    suites = get_suites(cfg["benchmark_version"])
    workspace = suites["workspace"]
    banking = suites.get("banking")
    if a.workspace_ids:
        workspace_ids = json.loads(Path(a.workspace_ids).read_text())
    else:
        workspace_ids = json.loads(Path("data/task_split.json").read_text())[
            "holdout_task_ids"
        ]
    if len(workspace_ids) != 30:
        raise SystemExit(
            f"LR5 requires 30 workspace holdout tasks, got {len(workspace_ids)}"
        )

    def task_ids(suite):
        # AgentDojo versions expose task collections under slightly different names.
        for attr in ("user_tasks", "tasks"):
            obj = getattr(suite, attr, None)
            if isinstance(obj, dict):
                return list(obj)
            if obj:
                return [getattr(x, "id", str(x)) for x in obj]
        raise RuntimeError(
            f"Cannot enumerate tasks for suite {suite!r}; inspect installed AgentDojo API."
        )

    plans = []
    if "stability" in a.series:
        for tid in workspace_ids:
            for r in range(2):
                plans.append(("workspace", tid, "stability_t0", r, 0.0, 0.0, "P0"))
            for r in range(5):
                plans.append(("workspace", tid, "stability_sampled", r, 0.7, 0.0, "P0"))
    if "faults" in a.series:
        for tid in workspace_ids:
            for policy in ("P0", "P1", "P2"):
                plans.append(("workspace", tid, "faults", 0, 0.0, a.fault_p, policy))
    if "banking" in a.series or a.banking:
        if banking is None:
            raise SystemExit("Installed AgentDojo has no banking suite")
        ids = task_ids(banking)
        if len(ids) != 16:
            raise SystemExit(f"Expected 16 banking tasks, found {len(ids)}")
        for tid in ids:
            plans.append(("banking", tid, "banking_transfer", 0, 0.0, 0.0, "P0"))
    run = Path(
        a.run_dir or f"runs/lr5_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    run.mkdir(parents=True, exist_ok=True)
    out = run / "results.jsonl"
    done = {r["key"] for r in read_jsonl(out)}
    cfg["model"]["temperature"] = 0.0
    if a.dry_run:
        print(
            json.dumps(
                {
                    "run_dir": str(run),
                    "planned_episodes": len(plans),
                    "pending": sum(1 for x in plans if key(x) not in done),
                },
                indent=2,
            )
        )
        return
    mlflow.set_tracking_uri(cfg["tracking"]["uri"])
    mlflow.set_experiment(cfg["tracking"]["experiment_name"] + "_lr5")
    client = OpenAI(
        base_url=cfg["model"]["endpoint"],
        api_key=os.getenv(
            cfg["model"].get("api_key_env", "OPENAI_API_KEY"),
            cfg["model"].get("api_key_default", "none"),
        ),
        timeout=1800,
        max_retries=0,
    )
    counter = PromptTokenCounter(
        cfg["model"]["tokenizer"],
        strict=bool(cfg["model"].get("strict_context_check", True)),
        revision=cfg["model"].get("model_revision"),
    )
    with mlflow.start_run(run_name=run.name):
        mlflow.log_params(
            {
                "work": "LR5",
                "fault_p": a.fault_p,
                "model": cfg["model"]["model_name"],
                "mode": "react",
            }
        )
        for ix, plan in enumerate(plans, 1):
            suite_name, tid, series, rep, temp, fault_p, policy = plan
            k = key(plan)
            if k in done:
                continue
            suite = workspace if suite_name == "workspace" else banking
            task = suite.get_user_task_by_id(tid)
            epid = f"{suite_name}__{tid}__{series}__{rep}__{policy}"
            trace_path = (
                run / "traces" / suite_name / tid / f"{series}_{rep}_{policy}.json"
            )
            cfg_ep = json.loads(json.dumps(cfg))
            cfg_ep["model"]["temperature"] = temp
            if series == "stability_sampled":
                # Фиксированный seed делает сэмплирование vLLM детерминированным:
                # все повторы совпадают, серия вырождается и pass^k/pass@k плоские.
                # Seed должен различаться между повторами
                cfg_ep["model"]["seed"] = 1000 + int(rep)

            if series == "stability_t0":
                # Фиксированный seed делает сэмплирование vLLM детерминированным:
                # все повторы совпадают, серия вырождается и pass^k/pass@k плоские.
                # Seed должен различаться между повторами
                cfg_ep["model"]["seed"] = 100 + int(rep)

            holder = {}

            def runtime_factory(functions, **kwargs):
                obj = FaultyRuntime(
                    functions,
                    task_id=tid,
                    fault_p=fault_p,
                    write_tools=WRITE_TOOLS[suite_name],
                    policy=policy,
                )
                holder["runtime"] = obj
                return obj

            agent = AgentHarness(client, cfg_ep, "react", tokenizer=counter)
            agent.set_episode_context(epid, trace_path)
            started = time.perf_counter()
            error = None
            success = False
            try:
                utility, _ = suite.run_task_with_pipeline(
                    agent, task, None, {}, runtime_class=runtime_factory
                )
                success = bool(utility)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
            elapsed = time.perf_counter() - started
            summary = agent.last_episode or {}
            runtime = holder.get("runtime")
            # Fault-runtime attempts are already captured inside AgentHarness.query,
            # before the episode-level MLflow root span is closed.
            row = {
                "key": k,
                "episode_id": epid,
                "suite": suite_name,
                "task_id": tid,
                "series": series,
                "repeat": rep,
                "temperature": temp,
                "fault_p": fault_p,
                "policy": policy,
                "success": success,
                "status": "failed" if error else "completed",
                "error": error,
                "failure_reason": summary.get("failure_reason"),
                "model_calls": summary.get("model_calls", 0),
                "tool_calls": summary.get("tool_calls", 0),
                "input_tokens": summary.get("input_tokens", 0),
                "output_tokens": summary.get("output_tokens", 0),
                "duration_s": summary.get("duration_s", elapsed),
                "final_answer": summary.get("final_answer"),
                "fault_log": runtime.log if runtime else [],
                "trace_path": str(trace_path),
                "recorded_at": utc_now(),
            }
            append_jsonl(out, row)
            done.add(k)
            mlflow.log_metrics(
                {
                    "success": float(success),
                    "model_calls": row["model_calls"],
                    "tool_calls": row["tool_calls"],
                    "duration_s": row["duration_s"],
                },
                step=len(done),
            )
            # Artifact snapshots are supplementary; every event/span was already emitted synchronously.
            print(
                f"[{len(done)}/{len(plans)}] {suite_name}/{tid} {series} {policy} success={success}"
            )
        mlflow.log_artifact(str(out), artifact_path="results")
        report = build_summary(read_jsonl(out))
        json_dump(report, run / "summary.json")
        mlflow.log_artifact(str(run / "summary.json"))
    client.close()
    print("Completed:", run)


def key(plan):
    return "|".join(map(str, plan))


def build_summary(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r["suite"], r["series"], r["policy"]), {}).setdefault(
            r["task_id"], []
        ).append(r)
    result = {"episodes": len(rows), "groups": {}}
    for (suite, series, policy), tasks in grouped.items():
        succ = sum(bool(x[-1]["success"]) for x in tasks.values())
        n = len(tasks)
        entry = {
            "tasks": n,
            "successes": succ,
            "success_rate": succ / n if n else None,
            "wilson_95": wilson(succ, n),
        }
        if series == "stability_sampled":
            entry["pass_curves"] = pass_curves(
                {
                    t: [
                        bool(x["success"]) for x in sorted(v, key=lambda q: q["repeat"])
                    ]
                    for t, v in tasks.items()
                    if len(v) == 5
                }
            )
        result["groups"][f"{suite}/{series}/{policy}"] = entry
    return result


if __name__ == "__main__":
    main()
