# Cryptocurrency MLOps Platform

Production-grade Machine Learning Operations platform for cryptocurrency price prediction using:
- **MariaDB ColumnStore** for analytical time-series storage
- **Airflow** for pipeline orchestration
- **MLflow** for experiment tracking
- **FastAPI** for prediction serving
- **Grafana** for monitoring and observability
- **Docker Compose** for containerized infrastructure

## Quick Start

### Prerequisites
- Ubuntu 20.04+ (Linux)
- Docker & Docker Compose
- Python 3.11+
- 8GB+ RAM, 20GB+ disk space

### Setup (5 minutes)

```bash
# 1. Clone and enter directory
cd crypto-mlops-platform

# 2. Create Python virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment file
cp .env.example .env

# 5. Start all services
docker-compose up -d

# 6. Verify services are running
docker-compose ps
```

### Access Services

| Service | URL | Purpose |
|---------|-----|---------|
| **MariaDB** | localhost:3307 | Analytical warehouse |
| **MLflow** | http://localhost:5000 | Experiment tracking |
| **Airflow** | http://localhost:8080 | Pipeline orchestration |
| **FastAPI** | http://localhost:8000 | Prediction API |
| **Grafana** | http://localhost:3000 | Monitoring dashboards |

## Project Structure

```
crypto-mlops/
├── config/                    # Configuration files
├── data/                      # Raw, processed, staging data
├── sql/                       # MariaDB schema & migrations
├── src/                       # Python source code
│   ├── database/              # DB connection & utilities
│   ├── ingestion/             # CSV loading pipeline
│   ├── processing/            # Feature engineering
│   ├── training/              # ML model training
│   ├── evaluation/            # Model evaluation metrics
│   ├── deployment/            # FastAPI prediction service
│   ├── monitoring/            # Drift & health monitoring
│   └── pipeline/              # Orchestration utilities
├── dags/                      # Airflow DAGs
├── docker/                    # Dockerfiles for each service
├── models/                    # Trained model artifacts
├── logs/                      # Application logs
├── mlruns/                    # MLflow experiment tracking
├── notebooks/                 # Jupyter notebooks for exploration
└── tests/                     # Unit & integration tests
```

## Architecture Overview

```
Data Sources (CSV)
       ↓
┌──────────────────────────────────┐
│  Ingestion Pipeline (Airflow)    │
└──────────────────────────────────┘
       ↓
┌──────────────────────────────────┐
│  Feature Engineering             │
│  (returns, volatility, MA)       │
└──────────────────────────────────┘
       ↓
┌──────────────────────────────────┐
│  MariaDB ColumnStore Warehouse   │
│  (Star Schema: Fact + Dimensions)│
└──────────────────────────────────┘
       ↓
┌──────────────────────────────────┐
│  Model Training (Airflow DAG)    │
│  RF / ARIMA / LSTM per coin      │
└──────────────────────────────────┘
       ↓
┌──────────────────────────────────┐
│  MLflow Experiment Tracking      │
│  Metrics, Artifacts, Models      │
└──────────────────────────────────┘
       ↓
┌──────────────────────────────────┐
│  FastAPI Prediction Service      │
│  (Containerized)                 │
└──────────────────────────────────┘
       ↓
┌──────────────────────────────────┐
│  Grafana Dashboards              │
│  (Monitoring & Observability)    │
└──────────────────────────────────┘
```

## Top 10 Cryptocurrencies

All models trained on these 10 coins (ranked by market cap, liquidity, historical stability):

1. **Bitcoin (BTC)** — Market leader, longest history, most data quality
2. **Ethereum (ETH)** — Largest smart contract platform, diverse use case
3. **Binance Coin (BNB)** — Exchange token, high liquidity
4. **Cardano (ADA)** — Research-backed protocol, stable
5. **Solana (SOL)** — High-speed blockchain, popular
6. **Dogecoin (DOGE)** — High trading volume, retail adoption
7. **Litecoin (LTC)** — Bitcoin fork, established, stable
8. **Bitcoin Cash (BCH)** — Bitcoin fork, large community
9. **Chainlink (LINK)** — Oracle network, unique use case
10. **Avalanche (AVAX)** — Newer blockchain, growing adoption

## Features & Capabilities

### ✅ Data Engineering
- Automated CSV ingestion (daily schedule)
- Data validation and quality checks
- Feature engineering (moving averages, returns, volatility)
- Batch loading into ColumnStore warehouse
- Incremental updates for new dates

### ✅ Machine Learning
- Time-series train/test split (80/20 temporal)
- **Random Forest** — baseline ensemble model
- **ARIMA** — statistical forecasting model
- **LSTM** — deep learning recurrent model
- Per-coin model training (10 separate models)
- Per-coin hyperparameter tuning

### ✅ MLOps
- **Experiment tracking** — parameters, metrics, artifacts logged to MLflow
- **Model versioning** — automatic model registry
- **Automated retraining** — 15-day schedule + performance triggers
- **A/B testing** — new vs production model comparison
- **Rollback capability** — fallback to previous model if degradation

### ✅ Deployment & Serving
- **FastAPI** — high-performance prediction API
- **Model loading** — efficient in-memory model serving
- **Swagger documentation** — auto-generated API docs
- **Request validation** — Pydantic schemas
- **Containerized** — Docker deployment ready

### ✅ Monitoring & Observability
- **Grafana dashboards** — ML metrics, data quality, system health
- **Drift detection** — model performance degradation alerts
- **Data drift monitoring** — distribution changes in inputs
- **Prometheus metrics** — system-level monitoring
- **Structured logging** — debug, troubleshoot, audit trail

## Key Concepts

### Why MariaDB ColumnStore?

| Aspect | ColumnStore | Row Storage |
|--------|-----------|------------|
| **Query Type** | Analytical (aggregations) | Transactional (CRUD) |
| **Compression** | 80-90% typical | No compression |
| **Performance** | 10-100x faster analytics | Fast single rows |
| **Use Case** | Time-series aggregations ✅ | Row lookups ✅ |

### Star Schema Warehouse

**Advantages**:
- ✅ Fast analytical queries (fewer joins)
- ✅ Scalable to billions of rows
- ✅ Clear business logic (fact vs dimension)
- ✅ Easy to add new dimensions

**Tables**:
- `dim_coin` — cryptocurrency metadata
- `dim_time` — date/time dimensions
- `fact_crypto_prices` — ColumnStore OLAP table

### Per-Coin Model Training

Each cryptocurrency gets separate models because:
- ✅ Different trading patterns and volatility
- ✅ Better hyperparameter optimization
- ✅ Easier to debug and monitor
- ✅ Independent retraining schedules

## Development Workflow

### Phase-by-Phase Implementation

```bash
# Phase 1: Environment Setup (YOU ARE HERE)
✅ Folder structure
✅ Virtual environment
✅ Git initialization
✅ Requirements.txt

# Phase 2: Docker Infrastructure
→ docker-compose.yml
→ Service networking
→ Health checks

# Phase 3: MariaDB ColumnStore
→ Database creation
→ Star schema design
→ Index creation

# ... (phases 4-12 follow)
```

### Common Commands

```bash
# Virtual environment
source venv/bin/activate
pip install -r requirements.txt

# Docker orchestration
docker-compose up -d              # Start all services
docker-compose ps                 # Check status
docker-compose logs -f <service>  # View logs
docker-compose down -v            # Stop & clean

# Database
docker exec -it crypto-mariadb mysql -u root -proot

# MLflow UI
open http://localhost:5000

# Airflow UI
open http://localhost:8080

# API testing
curl http://localhost:8000/docs
```

## Troubleshooting

### Docker Issues

**Services won't start**
```bash
# Check logs
docker-compose logs mariadb

# Rebuild containers
docker-compose down -v
docker-compose up -d --build
```

**Port conflicts**
```bash
# Check who's using port 3307
lsof -i :3307

# Kill process or change port in .env
```

### Database Issues

**Connection refused**
```bash
# Wait for MariaDB to start
sleep 10 && docker-compose ps

# Verify ColumnStore plugin
docker exec crypto-mariadb mysql -e "SHOW ENGINES;"
```

### Python Issues

**ModuleNotFoundError**
```bash
# Verify venv is activated
which python  # Should show /path/to/venv/bin/python

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## Next Steps

1. ✅ Complete Phase 1 (README, .env, requirements)
2. → Proceed to Phase 2 (Docker Infrastructure)
3. → Phase 3 (MariaDB ColumnStore)
4. → Continue through Phase 12 (Production Architecture)

## Documentation

- `CLAUDE.md` — Comprehensive project architecture & decisions
- `dags/README.md` — Airflow DAG documentation
- `sql/README.md` — Database schema documentation
- `src/README.md` — Python module documentation

## License

Educational project for university coursework.

---

**Questions?** Refer to CLAUDE.md for detailed architecture decisions and troubleshooting.
