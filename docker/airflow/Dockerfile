FROM apache/airflow:2.9.3-python3.11

# Run as root to install system packages
USER root

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    build-essential \
    default-libmysqlclient-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Switch back to airflow user
USER airflow

# Install Python packages
RUN pip install --upgrade pip setuptools wheel

COPY requirements-airflow.txt /tmp/requirements-airflow.txt
RUN pip install --no-cache-dir -r /tmp/requirements-airflow.txt

# Set working directory
WORKDIR /home/airflow

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/home/airflow/dags:/home/airflow/plugins:/home/airflow/src
