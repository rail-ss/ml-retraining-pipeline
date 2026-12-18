FROM apache/airflow:slim-2.10.5-python3.11

# Install the database driver and Airflow's FAB auth manager at release constraints.
RUN pip install --no-cache-dir "apache-airflow[postgres,fab]==2.10.5" \
    --constraint "${HOME}/constraints.txt"

COPY requirements.txt /tmp/project-requirements.txt
RUN pip install --no-cache-dir -r /tmp/project-requirements.txt \
    && pip check \
    && python -c "import pycaret, mlflow; from pycaret.classification import ClassificationExperiment" \
    && mkdir -p /opt/airflow/mlflow-store/artifacts

# Mount point of the airflow-logs volume: Docker copies this owner (airflow, GID 0) into an empty volume.
RUN mkdir -p /opt/airflow/logs

# LightGBM needs the OpenMP runtime missing from the slim image.
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
USER airflow
RUN python -c "import lightgbm, catboost, xgboost"
