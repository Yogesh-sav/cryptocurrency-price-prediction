# Cryptocurrency Price Prediction MLOps Platform

A clean university MLOps project for cryptocurrency price prediction using MariaDB, Docker, MLflow, Airflow, FastAPI, and Python.

The system ingests historical CSV data and recent Coinbase API data, stores it in MariaDB, creates machine learning features, trains models, tracks experiments in MLflow, serves predictions through FastAPI, and automates workflows using Airflow.

## Selected Cryptocurrencies

The final project uses only these 10 cryptocurrencies:

1. Bitcoin (BTC)
2. Ethereum (ETH)
3. Binance Coin (BNB)
4. Cardano (ADA)
5. Solana (SOL)
6. Dogecoin (DOGE)
7. Litecoin (LTC)
8. Chainlink (LINK)
9. Avalanche (AVAX)
10. Polkadot (DOT)

## Final Architecture

```text
CSV Dataset + Coinbase API
        |
        v
Python Ingestion Scripts
        |
        v
MariaDB Staging Tables
        |
        v
Data Cleaning and Feature Engineering
        |
        v
MariaDB Warehouse Fact Table
        |
        v
Model Training Pipeline
        |
        v
MLflow Experiment Tracking
        |
        v
Saved Model Files
        |
        v
FastAPI Prediction API
        |
        v
Airflow ETL and Retraining Automation


crypto-mlops-platform/
├── config/
├── dags/
├── data/
│   ├── raw/
│   └── staging/
├── docker/
├── models/
├── sql/
├── src/
│   ├── database/
│   ├── deployment/
│   ├── evaluation/
│   ├── ingestion/
│   ├── monitoring/
│   ├── processing/
│   └── training/
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
