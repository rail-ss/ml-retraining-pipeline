# Таблица соответствия заданию

Источник требований — задание «ML-процесс от мониторинга до A/B теста» (этапы 1–5, анализ, чек-лист самопроверки, требования к результату) и уточнения вебинара по итоговому ДЗ. Фактические результаты — сквозной прогон S0–S3 на чистом стенде 20.12.2026 (`make init`, `make demo`, раздел 11 [README](../README.md)), если не указано иное. Пункты, которые выполняются в Issue №9 (видео или презентация, сдача), отмечены отдельно в конце.

Обозначения статуса: **выполнено** — подтверждено фактическим запуском; **частично** — выполнено с оговоркой, указанной в строке; **Issue №9** — вне объёма Issue №8.

## Этап 1. Мониторинг data drift и запуск retraining

| Требование преподавателя | Где реализовано | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| DAG Airflow запускает проверку дрейфа минимум раз в сутки или по требованию | `dags/retraining_pipeline.py`: `schedule="@daily"`, ручной запуск с параметрами `scenario`, `intensity` | Airflow → DAG `retraining_pipeline` → Details; `make demo` запускает DAG через `airflow dags trigger` | **Выполнено.** Два ручных запуска `demo_s1_20261220T124932`, `demo_s2_20261220T125503` и плановый `scheduled__2026-12-19T00:00:00+00:00` — `success` | [граф S1](images/issue8-01-s1-no-drift-graph.jpg), [граф S2](images/issue8-02-s2-drift-graph.jpg), `data/demo/s1.json`, `s2.json` |
| Проверка дрейфа по обучающим и текущим данным: PSI, KS или change in mean | `src/drift/psi.py`, `src/drift/check.py`, задача `check_drift` | Журнал задачи `check_drift`, отчёт `drift_<date>.json` цикла | **Выполнено.** PSI 22 признаков и скоров Production-модели: S1 — max PSI признака 0,0044, PSI скоров 0,0052; S2 — max 0,1628, PSI скоров 0,2214 | [журнал S1](images/issue8-05-s1-check-drift-log.jpg), [журнал S2](images/issue8-03-s2-check-drift-log.jpg) |
| При превышении порога (PSI > 0,2) следующая задача запускает переобучение | `src/drift/thresholds.json` (0,1 / 0,2, минимум 3 ключевых признака), задача `branch_on_drift` | Граф DAG: ветка `retrain` или `skip_retraining` | **Выполнено.** S1: дрейфа нет (`criteria_not_met`) → `skip_retraining`, `retrain` пропущена, версий 1 → 1. S2: дрейф (`score`) → `retrain` → `evaluate_and_register` | Графы S1/S2, `s1.json`: `problems: []` |

## Этап 2. AutoML с PyCaret

| Требование преподавателя | Где реализовано | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| PyCaret автоматически отбирает и обучает модель на новых данных | `src/training/run.py`, `retrain(sample="current")` в задаче `retrain` | MLflow → `credit-default-training` → run цикла S2 | **Выполнено.** Run `ff195258605e4318b3450b3fd95ea573` обучен на Current со сценарием `class_balance` 0,7 без ручных шагов | [журнал retrain](images/issue8-06-s2-retrain-log.jpg), [runs MLflow](images/issue8-07-mlflow-automl-runs.jpg) |
| `setup` → `compare_models` по многим алгоритмам с кросс-валидацией, выбор лучшей по метрике | `compare_models(sort="F1", n_select=3, budget_time=7)`, 5 групповых фолдов | Артефакт `comparison.csv` родительского run | **Выполнено.** Шесть моделей (CatBoost, RF, Extra Trees, LR, LightGBM, XGBoost); лучшая по CV F1 — CatBoost 0,8104, затем `tune_model` принят (variant `tuned`), порог по OOF 0,27 | [comparison.csv](images/issue8-09-pycaret-compare-models.jpg), [F1 и др.](images/issue8-10-pycaret-compare-models-f1.jpg) |
| Автоматический лог в MLflow (`log_experiment=True` в `setup`) | `src/training/run.py`: `setup(..., log_experiment=True, experiment_name="credit-default-training")` | Дочерние runs под родительским run | **Выполнено.** 11 дочерних runs PyCaret под run S2 | [runs MLflow](images/issue8-07-mlflow-automl-runs.jpg), [сравнение runs](images/issue8-08-mlflow-compare-runs.jpg) |
| Сохранить best_model и все эксперименты, включая метрики и гиперпараметры | `finalize_model`, `save_model`, логирование модели `model/` и артефактов `original.json`, `tuned.json`, `threshold.json`, `schema.json` | Run → Overview, Artifacts | **Выполнено.** 72 параметра и 105 метрик в run B; модель pyfunc зарегистрирована как версия 2 | [обзор run B](images/issue8-11-mlflow-run-b-overview.jpg), [параметры и метрики](images/issue8-12-mlflow-run-b-params-metrics.jpg) |

## Этап 3. Регистрация модели в MLflow

| Требование преподавателя | Где реализовано | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| После тренировки автоматически зарегистрировать модель в Model Registry через Python API | `src/registry/lifecycle.py`, задача `evaluate_and_register` | MLflow → Models → `credit-default-model` | **Выполнено.** Run S2 зарегистрирован как версия 2 в той же задаче DAG | [журнал evaluate_and_register](images/issue8-04-s2-evaluate-register-log.jpg) |
| Стадия Staging — после проверки метрик | Quality gate `evaluate_candidate`: ΔF1 ≥ −0,01 и ΔROC-AUC ≥ −0,01 к Production на одном holdout | Журнал задачи, теги `gate_*` версии | **Выполнено.** ΔF1 +0,1023, ΔROC-AUC +0,0068 → версия 2 в Staging, версия 1 осталась Production | Журнал evaluate_and_register, `s2.json` → `model_b.gate` |
| Стадия Production — если A/B-тест прошёл успешно | `src/analysis/apply.py`: `promote_to_production` или `archive_challenger` по правилу решения | Registry после S3, run `credit-default-ab-analysis` | **Выполнено (решение «не переводить»).** Правило применено автоматически: ΔF1 −0,1612, 95% CI [−0,1920; −0,1299] → версия 2 Staging → Archived, версия 1 осталась Production. Перевод в Production по той же ветке кода проверен тестами Issue №7 | [Registry](images/issue8-13-mlflow-registry-after-decision.jpg), [история версии 2](images/issue8-14-mlflow-version-b-history.jpg), [run анализа](images/issue8-15-mlflow-ab-analysis-run.jpg) |

## Этап 4. A/B-тест через Flask

| Требование преподавателя | Где реализовано | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| Flask-роутер по правилу направляет запросы на A (Production) и B (Staging) | `src/router/app.py`, `routing.py`: `bucket = int(sha256("соль:user_id"), 16) mod 100` | `GET /health` (режим `ab`), `GET /stats` | **Выполнено.** Режим `ab`, конфигурация 4: A — версия 1, B — версия 2, доля B 0,5; в прогоне 4 430 пользователей A и 4 570 B, несовпадений варианта с расчётом по соли 0, SRM p = 0,140 | [`/stats`](images/issue8-18-router-stats-split.png) показывает 18 000 запросов двух эмуляций. Из них 9 000 отобраны по ID принятой эмуляции в `s3_ab.json` → `simulation` |
| Логировать версию модели, входные признаки, результат предсказания | `src/router/journal.py` → `logs/ab_requests.csv` | Заголовок и строки журнала | **Выполнено.** Каждая строка: время, `request_id`, версия конфигурации, `user_id`, корзина, вариант, имя, версия и `run_id` модели, порог, 22 признака и `SEX` (аудит), скор, класс, задержка | `logs/ab_requests.csv` стенда |
| Динамическое изменение доли трафика (70/30, 50/50) | `POST /config {"traffic_b": …}`, история в `logs/ab_configs.jsonl` | `POST /config` и `GET /config` | **Выполнено.** До эксперимента S3: версия конфигурации 3 — доля B 0,3 (70/30), версия 4 — возврат к 0,5 (50/50) по дизайну | `s3_ab.json` → `share_change`, `ab_configs.jsonl` |

## Этап 5. Сбор метрик и анализ результатов

| Требование преподавателя | Где реализовано | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| Логирование всех запросов (csv, log-файл или БД) | `logs/ab_requests.csv`, `ab_ground_truth.csv`, `ab_configs.jsonl` | Проверка `summary_counts_match_joined` анализа | **Выполнено.** 9 000 из 9 000 ответов прогона записаны и связаны с метками по `request_id` без потерь; запросы отклонённой первой эмуляции (9 000) исключены и подсчитаны | `results.json` → `checks`, `excluded_requests` |
| ML-метрики: Accuracy, Precision, Recall, F1, ROC-AUC, матрица ошибок | `src/analysis/stats.py`, отчёт `ab_report.md` | `results.json` и отчёт анализа | **Выполнено.** Для A и B: F1, ROC-AUC, Precision, Recall, доля ошибок (= 1 − Accuracy), матрица ошибок | [метрики A и B](images/issue8-16-ab-metrics-comparison.png), `logs/ab-analysis/e2e-20261220-v1-v2/ab_report.md` стенда |
| Статистическая значимость: t-тест, хи-квадрат, p < 0,05 | `src/analysis/stats.py`, `decision.py` | `results.json` | **Частично (обоснованная замена t-теста).** F1 и ROC-AUC не являются средними по пользователям, поэтому вместо t-теста — независимый bootstrap ΔF1 и ΔROC-AUC с 95% CI и p-value; хи-квадрат — для доли ошибок и SRM; уровень 0,05 | [docs/ab_analysis.md](ab_analysis.md) |
| Бизнес-метрики (conversion, revenue, engagement); business-контроль (accuracy, recall) | Отчёт анализа | `ab_report.md` | **Частично.** Конверсия, выручка и вовлечённость к эмуляции на отложенной выборке неприменимы; контроль по доле ошибок, Precision и Recall выполнен | Раздел 13 README |
| Сравнить A и B за тестовый период и сделать вывод о переводе в Production | `src/analysis/decision.py`: шесть условий, зафиксированных в дизайне до трафика | Отчёт анализа, решение | **Выполнено.** A: F1 0,5423, ROC-AUC 0,7783; B: F1 0,3810, ROC-AUC 0,7735. Не выполнены условия ΔF1 > 0, p < 0,05, нижняя граница CI > 0 → «не переводить» | [bootstrap](images/issue8-17-ab-bootstrap-distributions.png), раздел 11 [README](../README.md) |
| Размер выборки A/B рассчитывается заранее (вебинар) | `src/analysis/design.py`, statsmodels `NormalIndPower` | `data/demo/ab_design.json` | **Выполнено.** Дизайн `e2e-20261220-v1-v2` зафиксирован до трафика: MDE 0,055, α 0,05, мощность 0,8, требуется 2 951 на группу, ожидается A 4 430 / B 4 570 | `s3_ab.json`, `ab_design.json` |
| Сравнение с учётом разброса по фолдам CV (вебинар) | `cv_*_mean`, `cv_*_low`, `cv_*_high` в run обучения | Метрики run в MLflow | **Выполнено.** Минимум–максимум F1 пяти фолдов у A 0,449367–0,483384, у B 0,793201–0,833803. Приближённый 95%-й t-интервал среднего у A 0,447112–0,486767, у B 0,795697–0,835595. Фолды зависимы из-за пересечения обучающих частей | Метрики пяти фолдов в MLflow, [методика](training.md), `s0_init.json`, `s2.json` |

## Чек-лист самопроверки

| Требование преподавателя | Где реализовано | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| DAG корректно отслеживает drift и только при drift > threshold инициирует retraining | `check_drift`, `branch_on_drift` | Запуски S1 и S2 | **Выполнено.** S1 без переобучения, S2 с переобучением | Графы S1/S2 |
| PyCaret без ручных шагов (setup → compare_models → save_model) | `src/training/run.py` в задаче DAG | Запуск S2 | **Выполнено.** Обучение запущено DAG, ручных шагов нет | Журнал retrain |
| Все эксперименты и параметры логируются в MLflow | PyCaret `log_experiment`, run обучения, run `credit-default-ab-analysis` | MLflow | **Выполнено.** Runs обучения A и B с дочерними runs PyCaret; run `2e0bd05dccb34310af9f15f18ceb325c` эксперимента `credit-default-ab-analysis` с параметрами дизайна, метриками, решением и артефактами | Скриншоты MLflow |
| Новая модель попадает в Registry со всеми метриками и стадиями | `src/registry/` | Models → версии и теги | **Выполнено.** Версии 1 и 2 с тегами quality gate и `ab_*`; история стадий версии 2: None → Staging (gate_passed) → Archived (ab_rejected) | [история версии 2](images/issue8-14-mlflow-version-b-history.jpg) |
| Роутер правильно делит трафик и логирует все заявки с версией модели | `src/router/` | Проверки `variant_matches_salt`, SRM | **Выполнено.** Все проверки данных анализа пройдены (30 из 30), включая соответствие варианта соли и счётчиков сводки; SRM p = 0,140 | `results.json` → `checks`, `srm` |
| Все метрики сверяются в едином log/report, есть business-контроль | `ab_report.md`, `results.json` | Отчёт анализа | **Выполнено.** Один отчёт `ab_report.md` и `results.json`: метрики A и B, разницы, CI, p-value, SRM, доля ошибок, условия и решение | [метрики A и B](images/issue8-16-ab-metrics-comparison.png) |
| Версионирование кода, конфигурация через `.env` | Git, `.env.example`, параметры Compose | `git log`, `.env.example` | **Выполнено.** Публичный репозиторий, история PR #10–#16; параметры портов, PSI, доли B и соли — в `.env.example` | [`.env.example`](../.env.example) |
| Пайплайн и результаты в отдельном публичном репозитории | GitHub `rail-ss/ml-retraining-pipeline` | Видимость репозитория | **Выполнено.** Репозиторий публичный | https://github.com/rail-ss/ml-retraining-pipeline |

## Требования к результату

| Требование преподавателя | Где реализовано | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| 1. Код Airflow DAG с мониторингом drift, AutoML и регистрацией | `dags/retraining_pipeline.py`, `src/pipeline/` | `airflow dags list-import-errors`, запуски S1/S2 | **Выполнено** | [docs/airflow_dag.md](airflow_dag.md) |
| 2. Скрипт PyCaret AutoML | `src/training/` | Запуск S2, тесты `tests/test_training*.py` | **Выполнено** | [docs/training.md](training.md) |
| 3. Код регистрации в Registry с переходом в Staging | `src/registry/` | Запуск S2, тесты Registry | **Выполнено** | [docs/model_registry.md](model_registry.md) |
| 4. Flask-роутер с логированием всех запросов и предсказаний | `src/router/` | `make demo` (S3), тесты роутера | **Выполнено** | [docs/ab_router.md](ab_router.md) |
| 5. Описание процесса и краткий отчёт с анализом A/B | README, `docs/`, отчёты анализа | README, раздел 11 | **Выполнено** | [README](../README.md) |

## Issue №9 (вне объёма Issue №8)

| Требование преподавателя | Где будет выполнено | Как проверить | Фактический результат | Доказательство |
| --- | --- | --- | --- | --- |
| Демонстрация работы пайплайна и результатов A/B-теста в виде презентации или видео | Issue №9 по [сценарию демонстрации](demo_script.md) | Ссылка на видео или презентацию | Не выполнено: запись видео — задача Issue №9 | — |
| Сдать ссылку на репозиторий и видео или презентацию со скриншотами до 11 января | Issue №9 | Отправленная работа | Не выполнено | — |
