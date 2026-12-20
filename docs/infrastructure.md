# Инфраструктура стенда

Подробности окружения Docker Compose (Issue 1). Схема, версии компонентов и быстрый старт — в [README](../README.md).

## Устройство стенда

Команды `src.demo s3` и `summary` выполняются в контейнере роутера. Для сверки DagRun они читают метаданные той же БД Airflow, что и scheduler. Поэтому после обновления Compose нужно выполнить `make up` на рабочем стенде перед повтором. PostgreSQL для подключений из контейнера роутера по умолчанию открывает транзакции только для чтения (`PGOPTIONS`). В учебном стенде используется общая учётная запись БД. Настройка транзакций не ограничивает права самой роли.

Compose собирает один Python-образ для Airflow, MLflow и Flask. Сервисы используют общий исходный код `src/` в режиме чтения и каталог `data/`. У каждого процесса своя роль. Одноразовый `airflow-init` после готовности PostgreSQL запускает `scripts/airflow_init.py`. Скрипт проверяет запись в каталог журналов, применяет миграции и сверяет их с версией Airflow. Затем он создаёт администратора или подтверждает, что существующая учётная запись активна и имеет роль `Admin`. Любая ошибка завершает контейнер с ненулевым кодом без вывода пароля. Штатный результат — `Exited (0)` при первом и повторном запуске. Веб-сервер и scheduler запускаются только после успешной инициализации и готовности MLflow. Scheduler исполняет задачи локально. PostgreSQL доступен внутри сети Compose.


Официальный slim-образ Airflow содержит release constraints для своего Python. Dockerfile устанавливает PostgreSQL-провайдер и FAB auth manager по этим ограничениям, затем добавляет ML-пакеты с сохранением версии Airflow. NumPy, pandas, SciPy, scikit-learn и joblib закреплены с учётом зависимостей PyCaret. Сборка включает `pip check` и импорт классификатора. Полного lock-файла транзитивных зависимостей нет. [Constraints Airflow](https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt) · [Метаданные PyCaret](https://pypi.org/pypi/pycaret/3.3.2/json)

MLflow 2.17.2 поддерживает стадии Model Registry. В этой версии API стадий уже помечен устаревшим. [Документация Registry](https://mlflow.org/docs/2.17.2/model-registry.html)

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

В PowerShell замените оба заполнителя вместе с угловыми скобками. Проверка отклоняет записи MLflow, помеченные удалёнными (`lifecycle_stage` отличен от `active`). Том `airflow-db` хранит историю DAG и пользователей. Том `mlflow-store` хранит SQLite и содержимое артефактов. Том `airflow-logs` хранит журналы задач и scheduler. При повторном запуске используйте прежнее имя Compose-проекта. Опция `down -v` удаляет тома.

## Диагностика

- Если Docker сообщает об отсутствии named pipe, запустите Linux engine Docker Desktop и проверьте `docker info`.
- При занятом порте выполните `Get-NetTCPConnection -State Listen -LocalPort 5000,5001,8080`. Порты хоста задаются в `.env` переменными `MLFLOW_HOST_PORT`, `ROUTER_HOST_PORT` и `AIRFLOW_HOST_PORT` (по умолчанию 5000, 5001 и 8080), например `ROUTER_HOST_PORT=15001` и проверка Flask по адресу `http://127.0.0.1:15001/health`. Внутри сети Compose порты сервисов не меняются.
- При задержке или ошибке инициализации проверьте `docker compose ps -a` и `docker compose logs --tail=100 postgres airflow-init scheduler`. Строка `airflow-init: ERROR` называет неуспешный шаг. Причину ошибки DAG показывает `airflow dags list-import-errors` внутри scheduler.
- Журналы хранятся в именованном томе, поэтому их запись не зависит от UID пользователя хоста. Docker заполняет пустой том из образа, где каталог `/opt/airflow/logs` принадлежит пользователю Airflow (UID 50000, GID 0). Для копии на хост выполните `docker compose cp scheduler:/opt/airflow/logs ./logs/export`. Журналы прежних версий в каталоге `logs/` стенд больше не использует.
- При завершении процесса с кодом 137 проверьте доступную Docker память и `docker stats --no-stream`. Для экономии ресурсов настроены один web worker, один процесс разбора DAG и параллелизм задач 2.
- При сетевой ошибке сборки проверьте доступность указанного в сообщении реестра или пакета. Для повторной сборки используйте `docker compose build airflow-init`. База и артефакты находятся в отдельных томах.

## Ограничения и безопасность

- Стенд предназначен для локального обучения и демонстрации. Он не рассчитан на публикацию в общей сети, многопользовательский доступ или обработку конфиденциальных данных без дополнительной защиты.
- Значения из Compose и `.env.example` публичны: пароль Airflow `admin_demo`, пароль PostgreSQL `airflow_demo` и ключ `local-demo-only`. Для другого применения задайте собственные значения в локальном `.env` до первой инициализации. Смена пароля после инициализации требует изменения учётной записи в Airflow и PostgreSQL.
- Порты публикуются только на `127.0.0.1`. Сохраняйте этот префикс в `ports`: без него Docker открывает порт на всех интерфейсах, а его правила могут обходить межсетевой экран хоста. Loopback не защищает от других процессов и пользователей того же компьютера, а также от перенаправления портов. MLflow и Flask не требуют аутентификации.
- Для части закреплённых версий зависимостей, включая Airflow 2.10.5, MLflow 2.17.2, Flask 2.2.5 и Werkzeug 2.2.3, опубликованы уязвимости. Версии выбраны по совместимости с PyCaret 3.3.2 и Airflow 2.x. Их обновление требует отдельной проверки совместимости.
- Полного lock-файла нет. Повторная сборка в будущем может получить другие версии незакреплённых транзитивных пакетов или столкнуться с удалением образов и пакетов из реестров.
- Стенд испытан при 6,6 ГиБ памяти Docker. Работа при минимальном ориентире 4 ГБ не проверялась.
