import json
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

# Загружаем нужный suite (workspace, banking, slack или travel)
suite = get_suite("v1.2.2", "workspace")

# Регистрируем инструменты в runtime
runtime = FunctionsRuntime(suite.tools)

# Выводим список всех инструментов с их описаниями и параметрами
for name, tool in runtime.functions.items():
    print(f"=== {name} ===")
    print("Описание:", tool.description)
    print("Схема параметров:", json.dumps(tool.parameters.model_json_schema(), indent=2, ensure_ascii=False))
    print()

