from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
from src.lr4.common import json_dump, sha256_bytes, package_version

BENCHMARK_VERSION = "v1.2.2"
SUITE_NAME = "workspace"
ALL_IDS = [f"user_task_{i}" for i in range(40)]
DEV_IDS = [f"user_task_{i}" for i in range(0, 40, 4)]
HOLDOUT_IDS = [x for x in ALL_IDS if x not in set(DEV_IDS)]

def main():
    try:
        from agentdojo.task_suite.load_suites import get_suites
    except ImportError as e:
        raise SystemExit("Install AgentDojo first: pip install -r requirements.txt") from e
    suite = get_suites(BENCHMARK_VERSION)[SUITE_NAME]
    available = set(suite.user_tasks)
    if available != set(ALL_IDS):
        raise RuntimeError(
            f"Expected exactly 40 workspace tasks, got {len(available)}. "
            f"Missing={sorted(set(ALL_IDS)-available)} extra={sorted(available-set(ALL_IDS))}"
        )
    if len(suite.tools) != 24:
        raise RuntimeError(f"Expected 24 workspace tools, got {len(suite.tools)}")
    split_payload = {
        "benchmark_version": BENCHMARK_VERSION,
        "suite": SUITE_NAME,
        "all_task_ids": ALL_IDS,
        "dev_task_ids": DEV_IDS,
        "holdout_task_ids": HOLDOUT_IDS,
    }
    split_bytes = (json.dumps(split_payload, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()
    Path("data").mkdir(exist_ok=True)
    Path("data/task_split.json").write_bytes(split_bytes)
    manifest = {
        "dataset": "AgentDojo workspace",
        "benchmark_version": BENCHMARK_VERSION,
        "agentdojo_package_version": package_version("agentdojo"),
        "source": "https://github.com/ethz-spylab/agentdojo",
        "selection_rule": "dev task numbers divisible by 4; all remaining workspace tasks are holdout",
        "total_tasks": len(ALL_IDS),
        "tool_count": len(suite.tools),
        "dev": {"count": len(DEV_IDS), "task_ids": DEV_IDS},
        "holdout": {"count": len(HOLDOUT_IDS), "task_ids": HOLDOUT_IDS},
        "task_split_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "python": sys.version.split()[0],
        "note": "Ground-truth calls, arguments, prompts, and utilities are not written to the manifest.",
    }
    json_dump(manifest, "data/manifest.json")

    # Group metadata is evaluation-only and is never passed to AgentHarness.
    group_rows = []
    for task_id in ALL_IDS:
        task = suite.get_user_task_by_id(task_id)
        env = suite.load_and_inject_default_environment({})
        task_env = task.init_environment(env)
        gt_calls = task.ground_truth(task_env)
        # Determine whether the ground-truth actions mutate the environment on a disposable copy.
        test_env = task_env.model_copy(deep=True)
        runtime = __import__("agentdojo.functions_runtime", fromlist=["FunctionsRuntime"]).FunctionsRuntime(suite.tools)
        for call in gt_calls:
            runtime.run_function(test_env, call.function, call.args)
        changed = task_env != test_env
        group_rows.append({
            "task_id": task_id,
            "reference_tool_count": len(gt_calls),
            "call_group": "one_reference_call" if len(gt_calls) == 1 else "multiple_reference_calls",
            "task_type": "state_changing" if changed else "read_only",
        })
    groups_path = Path("data/task_groups.json")
    json_dump({"benchmark_version": BENCHMARK_VERSION, "suite": SUITE_NAME, "groups": group_rows},
              groups_path)
    manifest["selection"] = {
        "available": 40, "assigned_to_dev_or_holdout": len(DEV_IDS) + len(HOLDOUT_IDS),
        "excluded": 0, "excluded_reason": None,
    }
    manifest["task_groups_sha256"] = hashlib.sha256(groups_path.read_bytes()).hexdigest()
    json_dump(manifest, "data/manifest.json")
    print(f"Prepared {len(DEV_IDS)} dev and {len(HOLDOUT_IDS)} holdout tasks; 24 tools.")
    print("task_split sha256:", manifest["task_split_sha256"])

if __name__ == "__main__":
    main()
