# ml-retraining-pipeline

## 1. Цель проекта

Учебный проект по дисциплине «Бизнес-применение машинного обучения»: автоматизированный цикл сопровождения модели кредитного дефолта на датасете [Default of Credit Card Clients (UCI, CC BY 4.0)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Пайплайн проверяет дрейф данных по PSI, при дрейфе переобучает модель средствами PyCaret AutoML с логированием в MLflow, регистрирует кандидата в MLflow Model Registry и переводит его в Staging только после проверки качества, а затем сравнивает модели A (Production) и B (Staging) в A/B-тесте через Flask-роутер и переводит B в Production только по заранее зафиксированному статистическому правилу.

Задача — бинарная классификация (1 — дефолт), основная метрика — F1 положительного класса. `SEX`, `ID` и `user_id` не входят в признаки модели. A/B-трафик эмулируется на отложенной выборке: это учебный эксперимент, а не испытание на клиентах банка.

Соответствие каждому пункту задания с доказательствами — в [таблице соответствия](docs/requirements_matrix.md). Сценарий демонстрации — [docs/demo_script.md](docs/demo_script.md).

## 2. Архитектура

```mermaid
flowchart LR
    UCI[(UCI XLS, SHA-256)] --> INIT[make init: src.demo]
    INIT -->|разбиение, модель A| MLF
    subgraph Airflow
        DAG[DAG retraining_pipeline, @daily] --> PD[prepare_data] --> CD[check_drift: PSI]
        CD --> BR{branch_on_drift}
        BR -->|нет дрейфа| SK[skip_retraining]
        BR -->|дрейф| RT[retrain: PyCaret compare_models]
        RT --> ER[evaluate_and_register: quality gate]
        SK --> NT[notify]
        ER --> NT
    end
    PD --> DATA[(data/pipeline)]
    RT -->|runs, параметры, метрики, модель| MLF[MLflow tracking + Model Registry]
    ER -->|версия B: Staging| MLF
    MLF -->|Production = A, Staging = B| RTR[Flask A/B-роутер, Gunicorn]
    EM[Эмулятор трафика] -->|POST /predict| RTR
    RTR --> LOG[(logs/ab_requests.csv и др.)]
    LOG --> AN[src.analysis: дизайн, проверки, bootstrap, решение]
    AN -->|apply: Production или Archived| MLF
    PG[(PostgreSQL)] --- DAG
```

Docker Compose запускает PostgreSQL для метаданных Airflow из отдельного образа. Общий Python-образ используют MLflow (SQLite и артефакты в томе `mlflow-store`), Airflow webserver и scheduler (LocalExecutor), Flask-роутер (Gunicorn) и одноразовый `airflow-init`. Подробности окружения, проверка сохранности и диагностика — [docs/infrastructure.md](docs/infrastructure.md).

| Путь | Содержимое |
| --- | --- |
| `dags/` | DAG `retraining_pipeline` и служебный `healthcheck` |
| `src/data/`, `src/drift/` | Подготовка выборок, сценарии сдвига, PSI и правило дрейфа |
| `src/training/` | AutoML на PyCaret, подбор порога, логирование в MLflow |
| `src/registry/` | Регистрация версий, quality gate, Staging, промоушен и откат |
| `src/pipeline/` | Шаги DAG: подготовка цикла, дрейф, обучение, регистрация, сводка |
| `src/router/` | A/B-роутер, журналы, эмулятор трафика, проверка баланса групп |
| `src/analysis/` | Дизайн A/B-теста, проверки данных, статистика, правило решения, применение в Registry |
| `src/demo/` | Сквозной сценарий S0–S3 для `make init` и `make demo` |
| `tests/` | Unit-, интеграционные и smoke-тесты |
| `reports/`, `notebooks/` | Дизайн и отчёт A/B-теста Issue №7, ноутбук анализа |
| `docs/`, `docs/images/` | Подробная документация этапов, таблица соответствия, скриншоты |
| `data/`, `logs/` | Данные, записи сценария и журналы роутера. В Git не попадают |

## 3. Стек и версии

| Компонент | Версия |
| --- | --- |
| Python / Apache Airflow | 3.11.11 / 2.10.5 |
| PostgreSQL / MLflow | 16.8 / 2.17.2 |
| PyCaret / scikit-learn | 3.3.2 / 1.4.2 |
| LightGBM / CatBoost / XGBoost CPU | 4.7.0 / 1.2.8 / 2.1.4 |
| NumPy / pandas / SciPy / statsmodels | 1.26.4 / 2.1.4 / 1.11.4 / 0.15.0 |
| Flask / Werkzeug / Gunicorn | 2.2.5 / 2.2.3 / 23.0.0 |
| xlrd / pytest | 2.0.1 / 8.3.4 |

Версии согласованы с release constraints Airflow 2.10.5 для Python 3.11 и зависимостями PyCaret 3.3.2. MLflow 2.17.2 поддерживает стадии Model Registry, хотя API стадий в этой версии помечен устаревшим. Обоснование выбора и ссылки — [docs/infrastructure.md](docs/infrastructure.md).

## 4. Требования к окружению

- Git, Docker Engine с Linux-контейнерами и Compose v2. На Windows — Docker Desktop с WSL2.
- GNU Make для команд `make`; команды проверены из PowerShell. Без Make используйте эквиваленты PowerShell из раздела 6. Python на хосте не нужен.
- Память Docker: стенд проверен при 6,6 ГиБ; минимальный ориентир задания 4 ГБ не проверялся.
- Интернет: Docker Hub и PyPI для первой сборки образа, сайт UCI для загрузки датасета в `make init`.
- Свободные порты хоста 5000 (MLflow), 5001 (роутер) и 8080 (Airflow). Другие порты задаются в `.env`: `MLFLOW_HOST_PORT`, `ROUTER_HOST_PORT`, `AIRFLOW_HOST_PORT`. Все порты публикуются только на `127.0.0.1`.

## 5. Быстрый старт из чистого клона

```powershell
git clone https://github.com/rail-ss/ml-retraining-pipeline.git
cd ml-retraining-pipeline
Copy-Item .env.example .env
make up
make init
make demo
```

- `make up` собирает образ при первом запуске и ждёт готовности всех сервисов (`docker compose up -d --wait`).
- `make init` (S0) скачивает архив UCI, проверяет SHA-256 извлечённого файла `default of credit card clients.xls` (хеш ZIP записывает для справки), готовит разбиение, обучает модель A и переводит её в Production. Повторный вызов только проверяет состояние.
- `make demo` выполняет `make init` и сценарий S1–S3 (раздел 11). Шаги сохраняются в `data/demo/<шаг>.json`. Перед повторным использованием драйвер проверяет завершённые DagRun, версии и run ID моделей, а после S3 также решение, стадии, алиасы, теги и аналитический run. При расхождении команда завершается ошибкой. Проверьте, что каталог и тома принадлежат одному эксперименту. Загружать данные заново и исправлять Registry автоматически драйвер не будет.

Значения `.env.example` — публичные демонстрационные настройки для loopback. Для другого применения задайте собственные значения в `.env` до первой инициализации.

| Адрес | Назначение |
| --- | --- |
| [Airflow](http://127.0.0.1:8080) | DAG и история запусков. Демонстрационный вход `admin` / `admin_demo` |
| [MLflow](http://127.0.0.1:5000) | Эксперименты, runs, артефакты, Model Registry |
| [Роутер](http://127.0.0.1:5001/health) | Готовность, режим и версии моделей A/B |

Сценарий рассчитан на чистый стенд: `make init` не заменяет существующую Production-модель, а `make demo` не повторяет завершённый эксперимент. Имя Compose разделяет именованные тома, но каталоги `./data` и `./logs` привязаны к текущей копии проекта.

### Отдельный эксперимент без потери первого

В новом окне PowerShell из родительского каталога клонируйте ту же ревизию в свободный каталог. Не переносите туда `data`, `logs` или `.env` первого стенда. Выберите ещё не использованное имя Compose и свободные порты. Для параллельной работы все три порта должны отличаться от портов первого стенда.

```powershell
git clone https://github.com/rail-ss/ml-retraining-pipeline.git mlrp-second
Set-Location mlrp-second
Copy-Item .env.example .env
$env:COMPOSE_PROJECT_NAME = "mlrp-second"
$env:MLFLOW_HOST_PORT = "15040"
$env:ROUTER_HOST_PORT = "15041"
$env:AIRFLOW_HOST_PORT = "18090"
docker compose config --quiet
make up
make init
make demo
```

Команды второго стенда выполняйте в этом окне. При новом входе в каталог повторите четыре присваивания или закрепите значения в его `.env`. Первый каталог и его тома остаются на месте.

## 6. Команды Makefile

| Make | Эквивалент PowerShell | Действие |
| --- | --- | --- |
| `make up` | `docker compose up -d --wait` | Собрать и запустить стенд, дождаться готовности |
| `make init` | `docker compose exec -T scheduler python -m src.demo init` | S0: данные UCI, модель A в Production |
| `make demo` | `make init`, затем `python -m src.demo s1`, `s2` в `scheduler`, `s3 --router-url http://localhost:5001` и `summary` в `router` | Сквозной сценарий S0–S3 |
| `make ab-analysis` | `docker compose exec -T router python -m src.analysis --log-dir logs --design reports/ab_design.json --out logs/ab-analysis` | Повторный анализ A/B без изменения Registry; `AB_APPLY=1` применяет решение |
| `make test` | `docker compose exec -T scheduler python -m pytest -p no:cacheprovider -q tests` | Все тесты в контейнере, включая smoke-проверку сервисов |
| `make down` | `docker compose down` | Остановить стенд, сохранив тома |
| `make logs`, `make clean` | `docker compose logs -f --tail=100`, `docker compose rm -f airflow-init` | Журналы; удалить завершённый контейнер инициализации |

Повторный анализ A/B-теста сценария `make demo`: `make ab-analysis AB_DESIGN=data/demo/ab_design.json AB_SIMULATION=<simulation_id> AB_OUT=logs/ab-analysis/recheck`, где `simulation_id` — из `data/demo/s3_ab.json`. Для другого стенда передайте `COMPOSE="docker compose -p <имя> ..."`. `make down` сохраняет именованные тома и каталоги проекта.

## 7. Этапы пайплайна

1. **Данные** ([docs/data_and_drift.md](docs/data_and_drift.md)). Исходный XLS проверяется по SHA-256, очищается и детерминированно (seed 42) делится по клиентам на Reference — 15 000 строк для обучения A, Current — 6 000 «новых» строк для проверки дрейфа и переобучения, и A/B-выборку — 9 000 строк, которая в PSI и обучении не участвует. Пересечений клиентов между выборками нет.
2. **Дрейф** (там же). Задача `check_drift` сравнивает Current со сценарием сдвига и Reference по PSI признаков и PSI скоров Production-модели.
3. **Переобучение** ([docs/training.md](docs/training.md)). При дрейфе `retrain` запускает PyCaret на Current, выбирает модель по F1 и подбирает порог по OOF-прогнозам.
4. **Регистрация** ([docs/model_registry.md](docs/model_registry.md)). `evaluate_and_register` регистрирует версию и сравнивает её с Production на одной отложенной выборке. Прошедшая quality gate версия получает стадию Staging, Production не меняется.
5. **Оркестрация** ([docs/airflow_dag.md](docs/airflow_dag.md)). DAG `retraining_pipeline` (`@daily`, ручной запуск с параметрами сценария) связывает шаги 1–4 и публикует сводку цикла.
6. **A/B-тест** ([docs/ab_router.md](docs/ab_router.md)). Роутер закрепляет пользователя за A или B по хешу соли и `user_id`, журналирует версию модели, признаки и прогноз; доля B меняется через `POST /config`.
7. **Анализ и решение** ([docs/ab_analysis.md](docs/ab_analysis.md)). Дизайн с объёмом выборки фиксируется до трафика; после эмуляции проверки данных, bootstrap и правило решения дают «переводить» или «не переводить», `--apply` применяет решение в Registry.

## 8. PSI и правило переобучения

PSI = Σ (qᵢ − pᵢ) · ln(qᵢ / pᵢ) по 10 квантильным интервалам Reference; для категориальных признаков — по категориям. Пороги в `src/drift/thresholds.json`: 0,1 — умеренный, 0,2 — значимый (`PSI_THRESHOLD`).

Дрейф фиксируется, если выполнено хотя бы одно условие:

- значимый PSI (> 0,2) не менее чем у 3 из 14 ключевых признаков (`AGE`, `LIMIT_BAL`, `PAY_0`, `PAY_2`…`PAY_6`, `BILL_AMT1`…`BILL_AMT6`);
- значимый PSI скоров Production-модели (prediction drift).

Только тогда `branch_on_drift` направляет цикл в `retrain`; иначе выполняется `skip_retraining` и новых версий не появляется. Дрейф — сигнал к переобучению, а не доказательство деградации: допуск кандидата решают quality gate и A/B-тест. Обоснование числа признаков и калибровка сценариев — [docs/data_and_drift.md](docs/data_and_drift.md).

## 9. AutoML и Model Registry

`setup(..., log_experiment=True)` → `compare_models(sort="F1", n_select=3, budget_time=7)` по шести алгоритмам (Logistic Regression, Random Forest, Extra Trees, LightGBM, XGBoost, CatBoost) на фиксированных групповых фолдах → повторная CV тройки лидеров → `tune_model` лидера (принимается только при росте F1) → порог по OOF → `finalize_model` и `save_model`. `session_id` и все seed фиксированы. В эксперименте MLflow `credit-default-training` родительский run хранит таблицу `comparison.csv`, параметры, метрики по фолдам и приближённые t-интервалы средних CV, holdout-метрики, порог и модель; дочерние runs — каждую модель сравнения.

Стадии: новая версия → None; после quality gate (ΔF1 ≥ −0,01 и ΔROC-AUC ≥ −0,01 относительно Production на одном holdout) → Staging; Production — только по решению A/B-анализа; отклонённый кандидат → Archived. Алиасы `champion` и `challenger` отражают стадии. Начальная модель A на чистом стенде регистрируется `initialize_baseline` с файлом одобрения стенда `data/demo/baseline_approval.json`, в котором указан только run, обученный `make init`; остальные проверки базовой версии сохраняются. Подробности — [docs/model_registry.md](docs/model_registry.md).

## 10. A/B-роутер и анализ

- `POST /predict` — прогноз модели варианта пользователя; `GET /health`, `GET|POST /config` (доля B), `GET /stats`, `POST /reload` (перечитать стадии Registry).
- Вариант — `bucket = int(sha256("соль:user_id"), 16) mod 100`, B при `bucket < доля·100`: при неизменной конфигурации пользователь всегда попадает в один вариант.
- Журналы: `logs/ab_requests.csv` (время, версия конфигурации, вариант, версия и `run_id` модели, порог, все входные признаки, скор и класс), `logs/ab_configs.jsonl` (история конфигураций), `logs/ab_ground_truth.csv` (истинные метки эмулятора).
- Дизайн (`python -m src.analysis.design`) фиксирует до трафика модели, соль, долю B 0,5, гипотезы H0: F1(B) − F1(A) ≤ 0 против H1: > 0, α = 0,05, мощность 0,8, MDE и требуемый объём групп (statsmodels `NormalIndPower`).
- Анализ: проверки данных (иначе анализ не выполняется), метрики F1, ROC-AUC, Precision, Recall, доля ошибок и матрица ошибок для A и B, независимый bootstrap ΔF1 и ΔROC-AUC (5 000 повторений, 95% CI, p-value), хи-квадрат для доли ошибок, SRM-проверка баланса групп.

## 11. Краткий отчёт

### Сквозной прогон S0–S3 (Issue №8)

Прогон 20.12.2026 на отдельном Compose-проекте с пустыми томами: `make up`, `make init`, `make demo`. Начальное состояние — только код репозитория и официальный архив UCI; ранее обученные модели и чужой Registry не использовались. Записи шагов — `data/demo/*.json`, сводка — `data/demo/summary.json`.

| Этап | Результат |
| --- | --- |
| S0, `make init` (3 мин 23 с) | XLS UCI с SHA-256 `30c6be3a…0933`, версия данных `155b7d97…`. Модель A — CatBoost, порог 0,28; CV F1 0,467, holdout Reference: F1 0,510, ROC-AUC 0,756. Версия 1 → Production, роутер в режиме `a_only` |
| S1, DagRun `demo_s1_20261220T124932` (17 с) | Сценарий `none`: PSI скоров 0,0052, максимальный PSI признака 0,0044 → `skip_retraining`; `retrain` и `evaluate_and_register` пропущены, версий по-прежнему одна |
| S2, DagRun `demo_s2_20261220T125503` (2 мин 10 с) | Сценарий `class_balance` 0,7, зафиксирован до запуска: PSI скоров 0,2214 > 0,2 (признаки ≤ 0,163) → `retrain`. Лучшая в `compare_models` — CatBoost (CV F1 0,810), принят `tune_model`, порог 0,27. Quality gate на holdout Current (379 строк): F1 0,824 против 0,722 у A, ROC-AUC 0,821 против 0,814 → версия 2 в Staging, версия 1 осталась Production |
| S3, эксперимент `e2e-20261220-v1-v2` | Дизайн до трафика: соль `credit-default-ab-v1`, доля B 0,5, MDE 0,055, α 0,05, мощность 0,8 → нужно 2 951 на группу, ожидалось A 4 430 / B 4 570. До эксперимента доля B менялась через `POST /config` на 0,3 и обратно на 0,5. Эмуляция: 9 000 из 9 000 ответов, без ошибок и несовпадений варианта; все 30 проверок данных пройдены |

Для итоговых моделей фактический минимум и максимум F1 по пяти фолдам составили 0,449367–0,483384 у A и 0,793201–0,833803 у B. Приближённые 95%-е t-интервалы среднего F1 составили 0,447112–0,486767 и 0,795697–0,835595 соответственно. Обучающие части фолдов пересекаются, поэтому оценки зависимы. [Методика CV](docs/training.md).

В S3 плановый MDE 0,055 унаследован до трафика. При ориентире 0,05 хватало 3 570 пользователей на группу. Для фактического разбиения граница эффекта по условию ДИ при мощности 0,8 равна 0,04469. В исходном снимке дизайна и отчёте MLflow сохранились ошибочные пояснения из предыдущего опыта. Для показа используйте повторный расчёт без применения (раздел 6). Исходные данные, числовой план и решение сохранены.

| Метрика A/B | A (v1, Production) | B (v2, Staging) |
| --- | --- | --- |
| n | 4 430 | 4 570 |
| F1 | 0,5423 | 0,3810 |
| ROC-AUC | 0,7783 | 0,7735 |
| Precision / Recall | 0,5293 / 0,5559 | 0,2362 / 0,9852 |
| Доля ошибок | 0,2065 | 0,7116 |

ΔF1 = −0,1612, 95% CI [−0,1920; −0,1299], односторонний p = 1,000; ΔROC-AUC = −0,0049, 95% CI [−0,0296; +0,0199]; доля ошибок: χ² = 2 307,8, p < 0,001; SRM p = 0,140. Не выполнены условия ΔF1 > 0, p < 0,05 и нижняя граница CI > 0. **Решение — «не переводить»**: применено автоматически, версия 2 → Archived, версия 1 осталась Production, роутер перезагружен в режим `a_only`. Повторный `make ab-analysis` по тому же прогону дал тот же хеш результатов `0231c5f0…`.

Тот же сценарий из чистого клона `master` с изменениями Issue №8 (`.env` из `.env.example`, другие имя проекта и порты) воспроизвёл все значения: PSI, выбор модели и порог, quality gate, объём выборки, метрики A/B, CI и решение; `make up` 33 с при слоях образа из кэша сборки (сборка без кэша — 5 мин 27 с), `make init` 2 мин 25 с, `make demo` 10 мин 33 с, `make test` 2 мин 37 с. Идентификаторы run и версия данных в каждом прогоне свои.

При пороге 0,27 модель B выдала 92,74% положительных прогнозов. При диагностическом пересчёте на тех же скорах с порогом 0,28 положительными остаются 91,68%. Одна разница порогов не объясняет падение F1. Результат согласуется с обучением на Current с 70% дефолтов, изменением распределения скоров и выбором порога. В A/B-выборке дефолтов около 22%. Вклад каждого фактора отдельно не проверяли. Quality gate оценивал B на holdout того же сдвинутого Current и был пройден — офлайн-проверка на данных со сдвигом не гарантирует качество на реальном потоке. Именно этот случай A/B-тест и правило промоушена должны отсекать. Ранжирующая способность моделей сопоставима (ROC-AUC 0,77–0,78).

На скриншоте №18 счётчик `/stats` показывает 18 000 запросов двух эмуляций конфигурации 4. В анализ включены только 9 000 запросов принятой эмуляции по её `simulation_id`.

Первая эмуляция S3 отклонена проверкой `design_fixed_before_traffic`: из-за скачков часов контейнеров Docker Desktop (около 65 с) время части запросов оказалось раньше времени фиксации дизайна. Статистика не вычислялась, решение не применялось. Попытка записана в `data/demo/s3_ab.json`, сценарий дополнен паузой 90 с между дизайном и трафиком, а новая эмуляция выполнена по тому же дизайну; её 9 000 запросов анализировались отдельно от первой.

### Скриншоты

| Что | Файл |
| --- | --- |
| Airflow: запуски DAG, граф S1 (без дрейфа) и S2 (с дрейфом) | [запуски](docs/images/issue8-20-airflow-dag-runs.jpg), [граф S1](docs/images/issue8-01-s1-no-drift-graph.jpg), [граф S2](docs/images/issue8-02-s2-drift-graph.jpg) |
| Airflow: журналы PSI и переобучения | [check_drift S1](docs/images/issue8-05-s1-check-drift-log.jpg), [check_drift S2](docs/images/issue8-03-s2-check-drift-log.jpg), [retrain](docs/images/issue8-06-s2-retrain-log.jpg), [evaluate_and_register](docs/images/issue8-04-s2-evaluate-register-log.jpg) |
| PyCaret: таблица `compare_models` | [модели и метрики](docs/images/issue8-09-pycaret-compare-models.jpg), [F1, Kappa, MCC](docs/images/issue8-10-pycaret-compare-models-f1.jpg) |
| MLflow: эксперимент AutoML, сравнение runs, выбранная модель | [runs](docs/images/issue8-07-mlflow-automl-runs.jpg), [сравнение](docs/images/issue8-08-mlflow-compare-runs.jpg), [run B](docs/images/issue8-11-mlflow-run-b-overview.jpg), [параметры и метрики](docs/images/issue8-12-mlflow-run-b-params-metrics.jpg) |
| MLflow Registry: версии, стадии и история | [Registry после решения](docs/images/issue8-13-mlflow-registry-after-decision.jpg), [история версии 2](docs/images/issue8-14-mlflow-version-b-history.jpg) |
| A/B: распределение трафика, отчёт, решение | [`/stats`](docs/images/issue8-18-router-stats-split.png), [метрики A и B](docs/images/issue8-16-ab-metrics-comparison.png), [bootstrap](docs/images/issue8-17-ab-bootstrap-distributions.png), [run анализа](docs/images/issue8-15-mlflow-ab-analysis-run.jpg), [роутер после решения](docs/images/issue8-19-router-health-after-decision.png) |

![Метрики A и B](docs/images/issue8-16-ab-metrics-comparison.png)

### A/B-эксперимент Issue №7

Отдельный эксперимент `ab-20261220-v1-v2` на копии Registry основного стенда (B обучена при сдвиге `limit_shift` 0,35): A 4 534 / B 4 466 пользователей, F1 0,5310 / 0,5663, ΔF1 = +0,0353, 95% CI [−0,0020; +0,0713], односторонний p = 0,0282. Нижняя граница CI не выше 0 — **решение «не переводить»**, B переведена в Archived. Полный отчёт — [reports/ab_report.md](reports/ab_report.md), методика — [docs/ab_analysis.md](docs/ab_analysis.md). Этот эксперимент и прогон Issue №8 используют разные модели B и не объединяются.

## 12. Правила применения решения

B переводится в Production, только если выполнены все шесть условий: ΔF1 > 0; односторонний p < 0,05; нижняя граница 95% CI ΔF1 > 0; ROC-AUC(B) ≥ ROC-AUC(A) − 0,01; SRM p > 0,01; в обеих группах не меньше требуемого объёма. Иначе — «не переводить»: A остаётся в Production, B переводится в Archived. Отрицательный или незначимый результат — допустимый итог эксперимента.

Решение применяется только явно (`--apply`, `AB_APPLY=1`, этап S3 `make demo`) и только если результат связан с дизайном (хеши дизайна и результатов, версии и `run_id` моделей) и Registry не изменился с момента дизайна. Применение записывает run в эксперимент MLflow `credit-default-ab-analysis` и теги `ab_*` на обе версии; повторный вызов ничего не меняет. После решения роутер перезагружается и обслуживает только Production.

## 13. Ограничения

- A/B-тест — учебная эмуляция на отложенной выборке UCI: метки известны сразу, обратной связи клиентов нет. Бизнес-метрики задания (конверсия, выручка, вовлечённость) к этой постановке неприменимы; используются доля ошибок (1 − Accuracy), Precision и Recall.
- Сдвиги данных эмулируются сценариями (`class_balance`, `limit_shift`, `age_shift`); модель B прогона Issue №8 обучена на Current с долей дефолтов 0,7, а A/B-выборка этого сдвига не содержит.
- Вместо t-теста для F1 и ROC-AUC используется bootstrap: эти метрики не являются средними по пользователям.
- Стенд локальный: без аутентификации MLflow и роутера, публичные демонстрационные пароли, один хост, SQLite для MLflow, нет полного lock-файла зависимостей; для части закреплённых версий опубликованы уязвимости.
- На Docker Desktop (WSL2) замечены скачки часов контейнеров около 65 с. Сценарий делает паузу 90 с между фиксацией дизайна и трафиком; если проверка данных всё же отклонит прогон, попытка записывается в `data/demo/s3_ab.json`, и следующий `make demo` отправляет новый прогон по тому же дизайну.
- Полные ограничения по этапам — в разделах «Ограничения» документов `docs/`.

## 14. Возможные улучшения

- Реальная обратная связь с задержкой меток и последовательный (sequential) A/B-анализ.
- Бизнес-метрика ожидаемых потерь с матрицей стоимости ошибок, согласованной с заказчиком.
- PostgreSQL и объектное хранилище для MLflow, аутентификация сервисов, alias-API вместо устаревших стадий Registry.
- Lock-файл зависимостей, CI с тестами и сканированием уязвимостей, мониторинг дрейфа на реальном потоке.

## 15. Ссылки

- [Таблица соответствия заданию](docs/requirements_matrix.md) · [Сценарий демонстрации](docs/demo_script.md)
- [Инфраструктура](docs/infrastructure.md) · [Данные и дрейф](docs/data_and_drift.md) · [Обучение](docs/training.md) · [Model Registry](docs/model_registry.md) · [DAG Airflow](docs/airflow_dag.md) · [A/B-роутер](docs/ab_router.md) · [Анализ A/B](docs/ab_analysis.md)
- [Скриншоты](docs/images/) · [Отчёт A/B Issue №7](reports/ab_report.md) · [Ноутбук анализа](notebooks/ab_analysis.ipynb)
- Датасет: Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository, CC BY 4.0. https://doi.org/10.24432/C55S3H
