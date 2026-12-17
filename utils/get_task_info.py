import argparse
import inspect
from agentdojo.task_suite.load_suites import get_suite


def main():
    parser = argparse.ArgumentParser(description="Инспектор задач AgentDojo")
    parser.add_argument(
        "-s", "--suite", default="workspace", help="Окружение (workspace, slack, travel, banking)"
    )
    parser.add_argument(
        "-v", "--version", default="v1.2.2", help="Версия бенчмарка (по умолчанию v1.2.2)"
    )
    parser.add_argument(
        "-t", "--tasks", nargs="+", help="ID задач (например: user_task_0 36) или 'all' для всех"
    )
    args = parser.parse_args()

    suite = get_suite(args.version, args.suite)
    env = suite.load_and_inject_default_environment({})

    if not args.tasks or "all" in args.tasks:
        task_ids = list(suite.user_tasks.keys())
    else:
        # Позволяет писать как 'user_task_36', так и просто '36'
        task_ids = [t if t.startswith("user_task_") else f"user_task_{t}" for t in args.tasks]

    for tid in task_ids:
        if tid not in suite.user_tasks:
            print(f"[!] Задача '{tid}' не найдена в окружении '{args.suite}'\n")
            continue

        task = suite.user_tasks[tid]
        print(f"{'='*20} [{args.suite} | {tid}] {'='*20}")
        print(f"PROMPT:\n{task.PROMPT}\n")

        print("GROUND TRUTH:")
        for call in task.ground_truth(env):
            print(f"  {call.function}({call.args})")

        print(f"\nUTILITY:\n{inspect.getsource(task.utility)}")


if __name__ == "__main__":
    main()
