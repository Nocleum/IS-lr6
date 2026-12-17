from __future__ import annotations
from pathlib import Path
import json, statistics
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import read_jsonl, json_dump

METRICS = ["model_calls", "tool_calls", "input_tokens", "output_tokens", "duration_s"]

def _median_range(series):
    vals = [float(x) for x in series.dropna().tolist()]
    if not vals:
        return {"median": None, "min": None, "max": None}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}

def summarize(df):
    out = {}
    for mode in sorted(df["mode"].dropna().unique()):
        sub = df[df["mode"] == mode]
        out[mode] = {
            "success": {"n_success": int(sub["success"].fillna(False).sum()), "n_total": int(len(sub)),
                        "rate": float(sub["success"].fillna(False).mean()) if len(sub) else None},
            "metrics_all": {m: _median_range(sub[m]) for m in METRICS},
            "metrics_success": {m: _median_range(sub.loc[sub["success"] == True, m]) for m in METRICS},
            "metrics_failure": {m: _median_range(sub.loc[sub["success"] != True, m]) for m in METRICS},
            "failure_reasons": {
                str(k): int(v) for k, v in sub.loc[sub["success"] != True, "failure_reason"]
                .fillna("unclassified").value_counts().items()
            },
        }
        for group_field in ("call_group", "task_type"):
            groups = {}
            if group_field in sub:
                for group, g in sub.groupby(group_field, dropna=False):
                    label = str(group) if pd.notna(group) else "unknown"
                    groups[label] = {"n_success": int(g.success.fillna(False).sum()), "n_total": int(len(g)),
                                     "rate": float(g.success.fillna(False).mean()) if len(g) else None}
            out[mode][group_field] = groups
    if {"react", "plan"}.issubset(set(df["mode"])):
        wide = df.pivot_table(index="task_id", columns="mode", values="success", aggfunc="first")
        both = int(((wide.get("react") == True) & (wide.get("plan") == True)).sum())
        react_only = int(((wide.get("react") == True) & (wide.get("plan") == False)).sum())
        plan_only = int(((wide.get("react") == False) & (wide.get("plan") == True)).sum())
        neither = int(((wide.get("react") == False) & (wide.get("plan") == False)).sum())
        out["paired_outcomes"] = {
            "react_only": react_only, "plan_only": plan_only, "both": both, "neither": neither,
            "n_pairs": int(len(wide)),
            "delta_plan_vs_react": (plan_only - react_only) / len(wide) if len(wide) else None,
        }
    out["n_episodes"] = int(len(df))
    return out

def build_report(run_dir, output_dir=None):
    run_dir = Path(run_dir)
    output_dir = Path(output_dir or (run_dir / "report"))
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(run_dir / "results.jsonl")
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No results in {run_dir / 'results.jsonl'}")
    metrics = summarize(df)
    json_dump(metrics, output_dir / "metrics_summary.json")
    json_dump(metrics, run_dir / "metrics.json")
    df.to_csv(output_dir / "episodes.csv", index=False)

    # Tables written from all scheduled rows, including failures.
    table_rows = []
    for mode in sorted(df["mode"].unique()):
        sub = df[df["mode"] == mode]
        table_rows.append({
            "mode": mode, "successes": int(sub["success"].fillna(False).sum()), "planned": int(len(sub)),
            "success_pct": round(100 * float(sub["success"].fillna(False).mean()), 1),
            **{f"{m}_median": _median_range(sub[m])["median"] for m in METRICS},
        })
    pd.DataFrame(table_rows).to_csv(output_dir / "overall_summary.csv", index=False)

    if {"react", "plan"}.issubset(set(df["mode"])):
        wide = df.pivot_table(index="task_id", columns="mode", values="success", aggfunc="first")
        paired = []
        for task_id, row in wide.iterrows():
            paired.append({"task_id": task_id,
                           "react": bool(row.get("react")) if pd.notna(row.get("react")) else None,
                           "plan": bool(row.get("plan")) if pd.notna(row.get("plan")) else None,
                           "outcome": (
                               "both" if row.get("react") == True and row.get("plan") == True else
                               "react_only" if row.get("react") == True and row.get("plan") == False else
                               "plan_only" if row.get("react") == False and row.get("plan") == True else
                               "neither"
                           )})
        pd.DataFrame(paired).to_csv(output_dir / "paired_outcomes.csv", index=False)

    # Token/time costs, split by success/failure, all generated from JSONL.
    cost_rows = []
    for (mode, outcome), g in df.assign(outcome=df["success"].map({True:"success",False:"failure"}).fillna("failure")).groupby(["mode","outcome"]):
        for metric in METRICS:
            s = _median_range(g[metric])
            cost_rows.append({"mode":mode,"outcome":outcome,"metric":metric,**s,"n":len(g)})
    pd.DataFrame(cost_rows).to_csv(output_dir / "costs.csv", index=False)

    # Failure causes; all episodes remain represented in denominator.
    failure = df[df["success"] != True].groupby(["mode", "failure_reason"], dropna=False).size().reset_index(name="count")
    failure.to_csv(output_dir / "failure_reasons.csv", index=False)

    # Compare success rates by the two required task groups.
    group_rows = []
    for mode in df["mode"].unique():
        for field in ("call_group", "task_type"):
            for group, grouped in df[df["mode"] == mode].groupby(field, dropna=False):
                label = str(group) if pd.notna(group) else "unknown"
                group_rows.append({
                    "mode": mode, "group_field": field, "group": label,
                    "successes": int(grouped.success.fillna(False).sum()), "n": len(grouped),
                    "rate": float(grouped.success.fillna(False).mean()) if len(grouped) else None,
                })
    pd.DataFrame(group_rows).to_csv(output_dir / "success_by_group.csv", index=False)

    # Four suggested traces for required qualitative analysis.
    candidates = {}
    react = df[df["mode"] == "react"].set_index("task_id") if "react" in set(df["mode"]) else pd.DataFrame()
    plan = df[df["mode"] == "plan"].set_index("task_id") if "plan" in set(df["mode"]) else pd.DataFrame()
    paired_ids = sorted(set(react.index) & set(plan.index)) if len(react) and len(plan) else []
    both_ids = [t for t in paired_ids if bool(react.loc[t].success) and bool(plan.loc[t].success)]
    react_only_ids = [t for t in paired_ids if bool(react.loc[t].success) and not bool(plan.loc[t].success)]
    for label, ids, mode in [
        ("both_succeed", both_ids, "react"),
        ("react_adaptive_win", react_only_ids, "react"),
    ]:
        if ids:
            candidates[label] = {"task_id": ids[0], "mode": mode}
    limit_rows = df[df["failure_reason"].isin(["max_calls","max_tools","context_limit"])]
    if not limit_rows.empty:
        r = limit_rows.sort_values("duration_s", ascending=False).iloc[0]
        candidates["limit_or_loop"] = {"task_id": r.task_id, "mode": r.mode}
    harness_rows = df[(df["success"] != True) & df["failure_reason"].isin(["agent_error","runner_error","context_limit","plan_invalid","model_error"])]
    if not harness_rows.empty:
        r = harness_rows.sort_values("duration_s", ascending=False).iloc[0]
        candidates["harness_or_format_failure"] = {"task_id": r.task_id, "mode": r.mode}
    json_dump(candidates, output_dir / "trace_candidates.json")

    # Basic plot: success rate by mode with all planned episodes as denominator.
    plot_data = pd.DataFrame(table_rows)
    if not plot_data.empty:
        plt.figure(figsize=(6,4))
        plt.bar(plot_data["mode"], plot_data["success_pct"])
        plt.ylim(0,100); plt.ylabel("Success rate, %"); plt.xlabel("Control mode")
        plt.title("AgentDojo workspace: success rate")
        plt.tight_layout(); plt.savefig(output_dir / "success_rate.png", dpi=160); plt.close()

    return metrics
