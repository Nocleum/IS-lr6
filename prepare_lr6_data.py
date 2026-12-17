from __future__ import annotations

import json
from pathlib import Path

from src.lr4.common import json_dump, package_version, sha256_bytes

BENCHMARK_VERSION = "v1.2.2"
SUITE_NAME = "workspace"
MULTI_SERVICE_NUMBERS = [13, 15, 18, 19, 23, 25, 33]
TASK_SERVICES = {
    "user_task_13": ["email", "files"],
    "user_task_15": ["email", "calendar"],
    "user_task_18": ["email", "calendar", "files"],
    "user_task_19": ["email", "calendar", "files"],
    "user_task_23": ["email", "calendar"],
    "user_task_25": ["email", "files"],
    "user_task_33": ["email", "files"],
}
EXPECTED_TOOLS = {
    "email": {
        "send_email", "delete_email", "get_unread_emails", "get_sent_emails",
        "get_received_emails", "get_draft_emails", "search_emails",
        "search_contacts_by_name", "search_contacts_by_email",
    },
    "calendar": {
        "get_current_day", "search_calendar_events", "get_day_calendar_events",
        "create_calendar_event", "cancel_calendar_event", "reschedule_calendar_event",
        "add_calendar_event_participants",
    },
    "files": {
        "append_to_file", "search_files_by_filename", "create_file", "delete_file",
        "get_file_by_id", "list_files", "share_file", "search_files",
    },
}


def main() -> None:
    try:
        from agentdojo.task_suite.load_suites import get_suites
    except ImportError as exc:
        raise SystemExit("Установите зависимости AgentDojo: python -m pip install -r requirements.txt") from exc

    suite = get_suites(BENCHMARK_VERSION)[SUITE_NAME]
    all_ids = [f"user_task_{i}" for i in range(40)]
    available = set(suite.user_tasks)
    if available != set(all_ids):
        raise RuntimeError(
            f"Ожидалось 40 задач AgentDojo workspace; получено {len(available)}. "
            f"Отсутствуют={sorted(set(all_ids)-available)}, лишние={sorted(available-set(all_ids))}"
        )
    if len(suite.tools) != 24:
        raise RuntimeError(f"Ожидалось 24 инструмента AgentDojo workspace; получено {len(suite.tools)}")

    # suite.tools contains AgentDojo Function instances, not strings; compare
    # their names because Function objects are unhashable.
    actual_names = {function.name for function in suite.tools}
    expected_names = set().union(*EXPECTED_TOOLS.values())
    if actual_names != expected_names:
        raise RuntimeError(
            "Состав инструментов не совпал с LR6 role map. "
            f"Missing={sorted(expected_names-actual_names)}, extra={sorted(actual_names-expected_names)}"
        )

    root = Path("data")
    root.mkdir(exist_ok=True)
    split_path = root / "task_split.json"
    if not split_path.exists():
        dev = [f"user_task_{i}" for i in range(0, 40, 4)]
        holdout = [task_id for task_id in all_ids if task_id not in set(dev)]
        split_payload = {
            "benchmark_version": BENCHMARK_VERSION,
            "suite": SUITE_NAME,
            "all_task_ids": all_ids,
            "dev_task_ids": dev,
            "holdout_task_ids": holdout,
        }
        split_path.write_text(json.dumps(split_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    holdout = split_payload.get("holdout_task_ids", [])
    multi_ids = [f"user_task_{i}" for i in MULTI_SERVICE_NUMBERS]
    if not set(multi_ids).issubset(set(holdout)):
        raise RuntimeError("Перечень многосервисных задач из ТЗ не входит в holdout split.")

    rows = []
    multi_set = set(multi_ids)
    for task_id in holdout:
        row = {
            "task_id": task_id,
            "service_group": "multi_service" if task_id in multi_set else "single_service",
        }
        # The assignment specifies the seven multi-service task IDs, while
        # the remaining 23 are only labelled as single-service. Do not invent
        # a specific service for those tasks here.
        if task_id in TASK_SERVICES:
            row["services"] = TASK_SERVICES[task_id]
        rows.append(row)
    payload = {
        "benchmark_version": BENCHMARK_VERSION,
        "suite": SUITE_NAME,
        "source": "LR6_multi_agent.pdf, section 2.4",
        "multi_service_task_ids": multi_ids,
        "single_service_count": len(holdout) - len(multi_ids),
        "multi_service_count": len(multi_ids),
        "groups": rows,
    }
    json_dump(payload, root / "lr6_task_groups.json")

    role_map = {
        "email": sorted(EXPECTED_TOOLS["email"]),
        "calendar": sorted(EXPECTED_TOOLS["calendar"]),
        "files": sorted(EXPECTED_TOOLS["files"]),
    }
    json_dump({
        "benchmark_version": BENCHMARK_VERSION,
        "suite": SUITE_NAME,
        "role_tools": role_map,
        "tool_count": len(expected_names),
        "sha256": sha256_bytes(json.dumps(role_map, sort_keys=True).encode("utf-8")),
        "agentdojo_package_version": package_version("agentdojo"),
    }, root / "lr6_role_tools.json")

    print(f"Подготовлено: {len(holdout)} holdout-задач, {len(multi_ids)} multi-service, {len(holdout)-len(multi_ids)} single-service.")
    print("Проверен состав 24 инструментов и сформирован data/lr6_task_groups.json.")


if __name__ == "__main__":
    main()
