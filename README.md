# ml-retraining-pipeline

Учебный проект по мониторингу и переобучению модели кредитного дефолта. На первом этапе доступны конфигурация локального стенда, ручной DAG проверки связи и HTTP-проверка Flask. Подготовка данных, PSI, обучение, регистрация моделей и A/B-тестирование запланированы на следующие этапы.

## Устройство стенда

```mermaid
flowchart LR
    UI[Airflow webserver] --> PG[(PostgreSQL)]
    S[Airflow scheduler / LocalExecutor] --> PG
    S -->|healthcheck DAG по HTTP| M[MLflow tracking server]
    M --> V[(SQLite и артефакты)]
    Client[HTTP-клиент] --> F[Flask / Gunicorn]
```

Compose собирает один Python-образ для Airflow, MLflow и Flask. Сервисы используют общий исходный код `src/` в режиме чтения и каталог `data/`. У каждого процесса своя роль. Одноразовый `airflow-init` после готовности PostgreSQL применяет миграции и создаёт пользователя для интерфейса. Штатный результат для него — `Exited (0)`. Веб-сервер и scheduler ожидают инициализацию и готовность MLflow. Scheduler исполняет задачи локально. PostgreSQL доступен внутри сети Compose.

| Компонент | Версия |
| --- | --- |
| Python / Airflow | 3.11.11 / 2.10.5 |
| PostgreSQL / MLflow | 16.8 / 2.17.2 |
| PyCaret / scikit-learn | 3.3.2 / 1.4.2 |
| NumPy / pandas / SciPy | 1.26.4 / 2.1.4 / 1.11.4 |
| Flask / Werkzeug | 2.2.5 / 2.2.3 |
| xlrd / pytest | 2.0.1 / 8.3.4 |

Официальный slim-образ Airflow содержит release constraints для своего Python. Dockerfile устанавливает PostgreSQL-провайдер и FAB auth manager по этим ограничениям, затем добавляет ML-пакеты с сохранением версии Airflow. NumPy, pandas, SciPy, scikit-learn и joblib закреплены с учётом зависимостей PyCaret. Сборка включает `pip check` и импорт классификатора. Полного lock-файла транзитивных зависимостей нет. [Constraints Airflow](https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt) · [Метаданные PyCaret](https://pypi.org/pypi/pycaret/3.3.2/json)

MLflow 2.17.2 поддерживает стадии Model Registry. В этой версии API стадий уже помечен устаревшим. [Документация Registry](https://mlflow.org/docs/2.17.2/model-registry.html)

## Первый запуск

Нужны Git, Docker Engine с Linux-контейнерами и Compose v2. На Windows подходит Docker Desktop с WSL2. Минимальный ориентир задания — 4 ГБ ОЗУ для Docker. Стенд проверен на WSL2 с доступными Docker 6,6 ГиБ. Минимальный рабочий объём памяти экспериментально не измерялся. Нужен доступ к Docker Hub и PyPI для первой сборки. Порты 5000, 5001 и 8080 должны быть свободны. Python и GNU Make на хосте необязательны.

В корне чистого клона рабочей версии выполните `make up` или следующую команду PowerShell. Первый запуск загружает образы и устанавливает зависимости.

```powershell
docker compose up -d
docker compose ps -a
```

Дождитесь `healthy` у пяти постоянных сервисов. Значения для локальной демонстрации заданы в Compose и перечислены в `.env.example`. Копировать файл для запуска не требуется. Для переопределения значений до первой инициализации можно создать локальный `.env`. Параметры PSI и доля B зарезервированы для следующих этапов. При собственных параметрах PostgreSQL используйте значения, безопасные для подстановки в URL. Учётные данные первоначальной инициализации сохраняются в БД.

| Адрес | Назначение |
| --- | --- |
| [Airflow](http://127.0.0.1:8080) | DAG и история выполнения. Демонстрационный вход `admin` / `admin_demo` |
| [MLflow](http://127.0.0.1:5000) | Эксперименты, параметры, метрики и артефакты |
| [Flask](http://127.0.0.1:5001/health) | HTTP 200 и JSON с полем `status` |

## Команды

| Make | Эквивалент для PowerShell | Действие |
| --- | --- | --- |
| `make up` | `docker compose up -d` | Создать и запустить стенд |
| `make logs` | `docker compose logs -f --tail=100` | Следить за журналами |
| `make test` | `docker compose exec -T scheduler python -m pytest -p no:cacheprovider -q tests` | Проверить три HTTP-сервиса запущенного стенда |
| `make down` | `docker compose down` | Остановить проект, сохранив данные |
| `make clean` | `docker compose rm -f airflow-init` | Удалить только завершённый контейнер инициализации проекта |

После изменения Dockerfile или зависимостей выполните `docker compose build airflow-init`, затем `docker compose up -d`.

## Проверка DAG и сохранности

Из корня проекта в PowerShell:

```powershell
(Invoke-WebRequest http://127.0.0.1:5001/health).StatusCode
docker compose exec -T airflow python -m pip check
docker compose exec -T airflow python -c "import pycaret, mlflow; print(pycaret.__version__, mlflow.__version__)"
docker compose exec -T scheduler airflow dags list-import-errors
docker compose exec -T scheduler python tests/check_dag.py
```

Последняя команда запускает DAG через scheduler, дожидается `success`, находит соответствующий MLflow run и читает записанный артефакт. Сохраните JSON из последней строки. В Airflow откройте DAG `healthcheck` и найдите `dag_run_id`. В MLflow откройте эксперимент `infrastructure-healthcheck` и run с тем же именем. Сверьте Run ID, метрику `reachable=1` и файл `dag_run_id.txt`.

Для повторной проверки используйте оба сохранённых идентификатора:

```powershell
docker compose down
docker compose up -d
# После готовности сервисов подставьте идентификаторы первого запуска
docker compose exec -T scheduler python tests/check_dag.py --verify <DAG_RUN_ID> <MLFLOW_RUN_ID>
```

В PowerShell замените оба заполнителя вместе с угловыми скобками. Том `airflow-db` хранит историю DAG и пользователей. Том `mlflow-store` хранит SQLite и содержимое артефактов. При повторном запуске используйте прежнее имя Compose-проекта. Опция `down -v` удаляет тома. Каталог `logs/` хранит журналы задач на хосте.

## Каталоги

| Путь | Содержимое |
| --- | --- |
| `dags/`, `tests/` | DAG и проверки инфраструктуры |
| `src/router/` | Flask-приложение |
| `src/data/`, `src/drift/`, `src/training/`, `src/registry/`, `src/analysis/` | Каталоги для следующих этапов |
| `data/raw/`, `data/processed/` | Исходные и подготовленные данные |
| `notebooks/`, `reports/`, `docs/images/` | Ноутбуки, отчёты и иллюстрации |
| `logs/` | Локальные журналы Airflow |

## Диагностика

- Если Docker сообщает об отсутствии named pipe, запустите Linux engine Docker Desktop и проверьте `docker info`.
- При занятом порте выполните `Get-NetTCPConnection -State Listen -LocalPort 5000,5001,8080`. Если занят только 5001, перед запуском задайте в PowerShell `$env:ROUTER_HOST_PORT="15001"` и проверяйте Flask по адресу `http://127.0.0.1:15001/health`. Внутри сети Compose порт Flask остаётся 5001.
- При задержке инициализации проверьте `docker compose ps -a` и `docker compose logs --tail=100 postgres airflow-init scheduler`. Причину ошибки DAG показывает `airflow dags list-import-errors` внутри scheduler.
- При завершении процесса с кодом 137 проверьте доступную Docker память и `docker stats --no-stream`. Для экономии ресурсов настроены один web worker, один процесс разбора DAG и параллелизм задач 2.
- При сетевой ошибке сборки проверьте доступность указанного в сообщении реестра или пакета. Для повторной сборки используйте `docker compose build airflow-init`. База и артефакты находятся в отдельных томах.
