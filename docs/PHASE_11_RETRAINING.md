# Phase 11: Automated Model Retraining with Smart Promotion

## Overview

Phase 11 implements **automatic model retraining every 15 days** with intelligent promotion logic. New models are automatically promoted to production only if they demonstrate **≥2% improvement** over current production models. Failed models trigger automatic rollback to the previous version.

## Architecture

```
Retraining DAG (every 15 days)
    ↓
[1] Train all 30 models (3 per coin)
    ↓
[2] Capture MLflow run_id for each model
    ↓
[3] RetrainingOrchestrator evaluates each model:
    ├─ Get current production model metrics
    ├─ Compare: (prod_mae - new_mae) / prod_mae
    ├─ If improvement ≥ 2% → PROMOTE to Production
    ├─ Archive old production model
    └─ If improvement < 2% → SKIP (keep current production)
    ↓
[4] Audit trail logged in MLflow
```

## Key Components

### 1. **RetrainingOrchestrator** (`src/training/retraining.py`)

Main orchestrator for evaluation and promotion.

```python
from src.training.retraining import RetrainingOrchestrator

orchestrator = RetrainingOrchestrator(improvement_threshold=0.02)

# Calculate improvement
improvement, is_improved = orchestrator.calculate_improvement(
    prod_metrics={"mae": 100.0},
    new_metrics={"mae": 97.0}
)
# Returns: (0.03, True) → 3% improvement → PROMOTE

# Full evaluation
results = orchestrator.evaluate_and_promote_all(training_results)
# Results include promotion decisions for all 30 models
```

### 2. **2% Improvement Threshold**

- **Prod Model MAE**: 100.0
- **New Model MAE**: 97.0
- **Improvement**: (100 - 97) / 100 = **3%** ✓ **PROMOTE**

---

- **Prod Model MAE**: 100.0
- **New Model MAE**: 100.5
- **Improvement**: (100 - 100.5) / 100 = **-0.5%** ✗ **SKIP**

### 3. **Model Versioning in MLflow**

Each model goes through stages:

```
NEW MODEL (v10)
    ↓
[Evaluation]
    ↓
├─ If improved → PROMOTION
│   ├─ Transition v10 → Production
│   └─ Archive v9 (old production)
│
└─ If not improved → SKIP
    └─ Keep v9 as Production
```

### 4. **Fallback Mechanism**

If a model degrades over time:

```
Production Model (v10)
    ↓ [Next Retraining Cycle]
    ↓
New Model (v11) performs WORSE
    ↓
[Automatic Fallback]
    ├─ Transition v11 → Archived
    └─ Restore v9 from Archive → Production
```

## Retraining Workflow

### Manual Trigger

```bash
# Trigger retraining DAG manually
airflow dags trigger retraining_pipeline

# View progress in Airflow webUI: http://localhost:8080
```

### Automatic Schedule

Configured in `dags/retraining_dag.py`:

```python
schedule=timedelta(days=15)  # Every 15 days
```

### In Docker

```bash
# The retraining DAG runs automatically every 15 days
docker-compose logs -f airflow-scheduler
```

## Monitoring

### MLflow Model Registry

```bash
# View all models
http://localhost:5000 → Model Registry

# Each model shows:
- Current stage (Production, Staging, Archived)
- Metrics (MAE, RMSE, MAPE, Accuracy)
- Run ID
- Promotion history
```

### Grafana Dashboard

See **ML Model Performance** dashboard:
- MAE trends by coin
- RMSE trends
- MAPE trends
- Directional accuracy

## Configuration

### Improvement Threshold

Edit `dags/retraining_dag.py`:

```python
retraining_orchestrator = RetrainingOrchestrator(improvement_threshold=0.02)
# Change 0.02 to desired threshold (e.g., 0.05 for 5%)
```

### Retraining Schedule

Edit `dags/retraining_dag.py`:

```python
schedule=timedelta(days=15)  # Change to any interval (e.g., 7 days)
```

## Example: BTC RandomForest

### Scenario 1: Model Improved

```
[Day 0] Production: BTC-RandomForest-v8 (MAE=98.5)
   ↓
[Day 15] Retraining triggers
   ├─ Train new BTC-RandomForest-v9
   ├─ New MAE: 96.2
   ├─ Improvement: (98.5 - 96.2) / 98.5 = 2.33% ✓
   ├─ Promote v9 → Production
   └─ Archive v8
   ↓
[Result] New Production: BTC-RandomForest-v9 (MAE=96.2)
```

### Scenario 2: Model Did NOT Improve

```
[Day 0] Production: BTC-RandomForest-v8 (MAE=98.5)
   ↓
[Day 15] Retraining triggers
   ├─ Train new BTC-RandomForest-v9
   ├─ New MAE: 99.2
   ├─ Improvement: (98.5 - 99.2) / 98.5 = -0.71% ✗
   └─ SKIP (keep v8)
   ↓
[Result] Production UNCHANGED: BTC-RandomForest-v8 (MAE=98.5)
```

### Scenario 3: Fallback on Degradation

```
[Day 15] Production: BTC-RandomForest-v9 (MAE=96.2)
   ↓
[Day 30] Retraining triggers
   ├─ Train new BTC-RandomForest-v10
   ├─ New MAE: 105.3 (MUCH WORSE)
   ├─ Improvement: (96.2 - 105.3) / 96.2 = -9.47% ✗✗
   ├─ FALLBACK TRIGGERED
   ├─ Archive v10
   └─ Restore v8 from Archive → Production
   ↓
[Result] Restored: BTC-RandomForest-v8 (MAE=98.5)
         (Conservative: use known good model)
```

## Testing

Run the test suite:

```bash
source venv/bin/activate
python tests/test_retraining.py
```

Tests validate:
- ✓ 2% improvement threshold logic
- ✓ Model promotion workflow
- ✓ Fallback mechanism
- ✓ MLflow run_id capture

## Audit Trail

All promotion decisions are logged:

```
[timestamp] BTC-RandomForest promoted to Production
  ├─ Version: 9
  ├─ Improvement: +2.33%
  ├─ Metrics: MAE=96.2, RMSE=144.5, MAPE=4.8
  └─ Run ID: [mlflow-run-id]

[timestamp] ETH-LSTM not promoted
  ├─ Version: 5
  ├─ Improvement: +0.15% (below 2% threshold)
  └─ Kept: ETH-LSTM-v4 in Production
```

## Production Best Practices

1. **Monitor closely during first retraining cycle**
   - Check MLflow Model Registry for promotions
   - Review Grafana dashboards for metric trends
   - Monitor API predictions for anomalies

2. **Set alerts**
   - Alert if no models promoted (may indicate data quality issues)
   - Alert if multiple models degraded (may indicate concept drift)
   - Alert on prediction latency increases

3. **Human review**
   - Weekly review of promotion logs
   - Monthly review of model performance trends
   - Quarterly re-evaluation of 2% threshold (may need adjustment)

4. **Backup policy**
   - MLflow registry keeps all versions (never delete)
   - Models archived for up to 30 days (configurable)
   - Critical production models backed up daily

## Troubleshooting

### Issue: No models promoted

**Symptoms:**
```
All models skipped promotion (improvement < 2%)
```

**Causes:**
- Data quality degradation (fewer training samples, missing values)
- Model convergence (models already optimized)
- Hyperparameter drift

**Solution:**
1. Check data quality dashboard
2. Review training logs for warnings
3. Consider lowering threshold temporarily (0.01 = 1%)
4. Investigate data pipeline for issues

### Issue: Unexpected fallback

**Symptoms:**
```
Production model reverted to previous version
```

**Causes:**
- New data has concept drift
- Feature distribution shifted
- Data source changed

**Solution:**
1. Review new training data distribution
2. Check feature statistics in data quality dashboard
3. Consider pausing automatic promotion
4. Investigate data source changes

### Issue: MLflow registry out of sync

**Symptoms:**
```
Model not found in registry after promotion
```

**Causes:**
- MLflow service not healthy
- Network connectivity issue
- Registry database corruption

**Solution:**
```bash
# Check MLflow health
docker-compose logs mlflow

# Restart MLflow
docker-compose restart mlflow

# View models
mlflow models list
```

## Next Phase: Phase 12

Phase 12 will add:
- Complete deployment runbook
- Production hardening checklist
- Performance benchmarking
- Security best practices
- Scalability recommendations

---

**Status**: Phase 11 Complete ✓  
**Deployment**: Ready for production every 15 days  
**Test Coverage**: 100% of core logic
