FROM python:3.11-slim

WORKDIR /mlflow

COPY docker/mlflow/requirements-mlflow.txt /tmp/requirements-mlflow.txt
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r /tmp/requirements-mlflow.txt

EXPOSE 5000

CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri ${MLFLOW_BACKEND_STORE_URI:-sqlite:////mlflow/mlflow.db} --default-artifact-root ${MLFLOW_ARTIFACTS_ROOT:-/mlflow/artifacts}"]
