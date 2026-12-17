# ЛР6 — Мультиагентная система для AgentDojo workspace

Проект продолжает обвязку ЛР4/ЛР5 и реализует архитектуру **orchestrator-workers** из ТЗ ЛР6:

- **Оркестратор** получает запрос пользователя и видит только три инструмента-поручения: `ask_email_agent(task)`, `ask_calendar_agent(task)`, `ask_files_agent(task)`.
- **Email worker** видит 7 инструментов почты и 2 поиска контактов.
- **Calendar worker** видит только 7 инструментов календаря.
- **Files worker** видит только 8 инструментов диска.
- Каждый worker запускается с чистым контекстом и возвращает оркестратору текстовый итог. Исполнители работают с общей средой AgentDojo.
- Оркестратор не вызывает инструменты среды самостоятельно. Пары «вызов — результат» от worker записываются в сообщения для стенда в фактическом порядке; `ask_*_agent` в сообщения для стенда не попадают.

Вариант `single` использует `src/lr4/agent.py` — исходный ReAct harness ЛР5 без изменения его логики. Вариант `multi` использует `src/lr6/agent.py`.

**Важно:** в архиве есть baseline ЛР5: первый прогон `stability_t0`, `repeat=0`, `policy=P0`, 30 holdout задач, 12 успешных эпизодов и сохранённые trace. Новый мультиагентный эксперимент не запускался: для него нужен доступный OpenAI-compatible сервер модели из ЛР1. Код, проверки без модели и генератор отчёта подготовлены.

## 1. Требования и установка

- Python 3.10+.
- AgentDojo package `agentdojo==0.1.35`; benchmark suite `v1.2.2`, `workspace`.
- OpenAI-compatible API с настоящим `tool_calls` в ответах (локальный vLLM из ЛР1 либо внешний API).
- Контекст модели не меньше 16k токенов; текущий конфиг использует 27 500.
- В `configs/agent.yaml` по умолчанию сохранён профиль ЛР1: `Qwen/Qwen3-4B-Instruct-2507`, endpoint `http://127.0.0.1:8000/v1`, температура 0 и `max_tokens=1024`.

Установка в активное ML-окружение:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import agentdojo, openai, transformers, mlflow"
```

Не обновляйте вслепую общее ML-окружение, если установка `agentdojo` приводит к конфликтам. `requirements-lock.txt` из исходного проекта ЛР5 сохранён; при изменении окружения обновите его командой:

```bash
bash scripts/freeze_environment.sh
```

## 2. Подготовка данных и baseline

В проекте сохранены `data/manifest.json` и `data/task_split.json` из ЛР5. Разбиение курса: 10 dev-задач (номера, кратные четырём) и 30 holdout-задач.

```bash
python prepare_data.py
python prepare_lr6_data.py
```

`prepare_lr6_data.py` проверяет 40 задач и точный состав 24 инструментов AgentDojo, затем создаёт:

- `data/lr6_task_groups.json` — группы из ТЗ: 7 multi-service задач `13, 15, 18, 19, 23, 25, 33` и 23 single-service;
- `data/lr6_role_tools.json` — распределение инструментов между тремя исполнителями.

В архиве эти два JSON уже сформированы. Для сравнения с одиночным агентом используется запись `data/baseline_lr5.json`. Она выбирает ровно по одному эпизоду на каждую holdout-задачу из первого нулевого прогона ЛР5: `series=stability_t0`, `repeat=0`, `temperature=0.0`, `policy=P0`. Источник — `runs/lr5_20261217T165956_e37603/results.jsonl`; оригинальные результаты и trace сохранены.

## 3. Лимиты и архитектура

| Ограничение | Значение |
|---|---:|
| Вызовы модели оркестратора на эпизод | не более 8 |
| Вызовы модели одного исполнителя на одно поручение | не более 8 |
| Все вызовы модели на эпизод | не более 30 |
| Все вызовы инструментов среды на эпизод (общий счётчик) | не более 15 |
| Выход одного вызова модели | 1024 токена |

Handoff-вызовы `ask_*_agent` потребляют вызов модели оркестратора, но не считаются инструментами среды и не записываются в `stand_log`. Каждый реальный вызов инструмента worker, включая ошибочные попытки, увеличивает общий счётчик инструментов. Лимит инструментария общий для всех исполнителей.

Для каждого назначения создаётся новый контекст worker: системный промпт его роли и текстовая подзадача от оркестратора. История предыдущего worker ему не передаётся. В режиме эксперимента 2 к подзадаче добавляется полный исходный запрос пользователя.

Все вызовы модели, поручения и итоги исполнителей, фактические вызовы инструментов и результаты сохраняются в `traces/<task_id>/*.json` и `.jsonl`. В trace у каждого события есть роль и `assignment_id`.

## 4. Проверки без модели

```bash
pytest -q
python check_without_model.py
python check_ground_truth.py
python check_endpoint.py
```

Unit-тесты включают:

1. сценарий task 33: files worker ищет `client-meeting-minutes.docx`, затем email worker отправляет письмо; для стенда остаются только `search_files_by_filename` и `send_email`, в исходном порядке;
2. общий лимит 15 инструментов распределяется между files и calendar worker и останавливает эпизод ровно на 15-м вызове;
3. проверку разбиения всех 24 инструментов на роли `9 + 7 + 8`;
4. сохранённые проверки логики LR4/LR5 одиночного агента.

`check_ground_truth.py` запускает встроенный GroundTruthPipeline AgentDojo без LLM. Эти проверки не входят в экспериментальную статистику.

## 5. Эксперимент 1 — один агент или команда

Перед итоговым holdout прогоном изучите и зафиксируйте `reports/forecast.md`, конфигурацию и промпты. В проекте уже записан прогноз до эксперимента; это гипотеза, не измеренный результат.

### Отладка на 10 dev-задачах

```bash
python run_lr6.py --split dev --architecture multi
```

Одиночный вариант для контрольного прогона:

```bash
python run_lr6.py --split dev --architecture single
```

После отладки не меняйте промпты на holdout. Проверьте конфигурацию, затем проведите итоговый мультиагентный запуск:

```bash
python run_lr6.py --split holdout --architecture multi
```

Он запускает по одному эпизоду для каждой из 30 holdout-задач при температуре 0. Результаты append-only; для продолжения прерванного запуска используйте его каталог:

```bash
python run_lr6.py --split holdout --architecture multi --run-dir runs/<existing_run_id>
```

Одиночный baseline для основного сравнения берётся из существующего первого прогона ЛР5. Если с момента его получения менялись модель, промпты или лимиты, повторите одиночный запуск на тех же 30 задачах:

```bash
python run_lr6.py --split holdout --architecture single --config configs/baseline_lr5_agent.yaml
```

В этом случае вручную укажите `results.jsonl` нового одиночного запуска при построении отчёта через `--baseline-results` (формат baseline должен быть LR5 stability_t0 или таблица с колонками `task_id`, `success`, `model_calls`, `tool_calls`, `input_tokens`, `output_tokens`, `duration_s`).

## 6. Эксперимент 2 — что видит исполнитель

После первого мультиагентного прогона выберите 7 multi-service задач и 3 single-service задачи, на которых multi ошибся или потратил больше всего токенов. Повторите их, передавая worker не только подзадачу, но и исходный запрос:

```bash
python run_lr6.py --split holdout --architecture multi \
  --task-ids user_task_13 user_task_15 user_task_18 user_task_19 \
             user_task_23 user_task_25 user_task_33 \
             user_task_1 user_task_2 user_task_3 \
  --include-full-query
```

Команда выше — пример набора, а не обязательный выбор; замените три single-service задачи по фактическим результатам первого эксперимента. Запишите каталог второго запуска.

## 7. Отчёт и таблицы

После завершения эксперимента 1 отчёт строится автоматически. Вручную пересобрать его можно так:

```bash
python make_report.py --run-dir runs/<multi_run_id>
```

После эксперимента 2:

```bash
python make_report.py --run-dir runs/<multi_run_id> \
  --experiment2-run-dir runs/<full_query_run_id>
```

Для альтернативного baseline укажите `--baseline-results path/to/results.jsonl`.

Генератор формирует:

- `success_by_service_group.csv` — успешность single/multi отдельно для 7 и 23 задач;
- `pairwise_transitions.csv` — «оба», «только один», «только другой», «ни один»;
- `costs_summary.csv` — медианы, min/max и отношение затрат multi/single для вызовов модели, инструментов, токенов, времени и максимального входа одного вызова;
- `role_costs.json` — затраты по оркестратору и исполнителям;
- `multi_failure_reasons.csv` — причины неудач;
- `handoff_analysis.csv` и `handoff_analysis.json` — поручения, итоги исполнителей, фактические инструменты и trace-контекст для ручного анализа передачи информации;
- `experiment2_by_task.csv` — сравнение режима с полным запросом, если передан каталог эксперимента 2;
- `report.md` и `summary.json`.

В `handoff_analysis.csv` заполните вручную поля `manual_cause_from_lr6_spec` и `where_information_was_lost`: неверный исполнитель/неполное поручение; ошибка инструмента/аргументов; потеря данных в результате исполнителя; неверная сборка ответа оркестратором. Автоматический отчёт сохраняет фактические trace, но не подменяет ручную причинную оценку.

## 8. Структура проекта

```text
lr6/
├── configs/                 # конфиг ЛР6 и снимок конфига baseline ЛР5
├── data/                    # AgentDojo manifest, split, группы LR6 и baseline
├── prompts/                 # оркестратор и три worker-промпта
├── src/lr4/                 # исходный ReAct harness из ЛР5 (single baseline)
├── src/lr5/                 # вспомогательные метрики/утилиты ЛР5
├── src/lr6/agent.py         # новая иерархическая мультиагентная реализация
├── runs/                    # сохранённые результаты и trace ЛР5 + новые запуски ЛР6
├── tests/                   # unit-тесты single и multi
├── run_lr6.py               # runner ЛР6
├── prepare_lr6_data.py      # проверка инструментов и группы 7/23
└── make_report.py           # генератор отчёта ЛР6
```

Старые runner и report ЛР5 сохранены под именами `run_experiment_lr5.py`, `run_lr5.py`, `make_report_lr5.py`, `check_without_model_lr5.py`; основной путь выполнения лабораторной — скрипты ЛР6 выше.
