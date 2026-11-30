# Group G157 — MP198: Parcel Delivery Days (Kochi)

**Course:** SCSE3040 MLOps Mini Project  
**Group ID:** G157  
**Problem ID:** MP198 — Parcel Delivery Days (Kochi)  
**Faculty:** Dr. Ravi Pratap (Batch 66)

## Team Members
- `S24CSEU1232` — Aryaman Verma
- `S24CSEU2481` — Chirag Sharma

## Pipeline Overview
- **Data Versioning:** DVC (`data/raw/train.csv.dvc`, `data/raw/later.csv.dvc`)
- **Data Audit & Cleaning:** `src/mp198/audit.py`, `src/mp198/cleaning.py`
- **Experiment Tracking & Registry:** MLflow (`sqlite:///mlflow.db`) with `@champion` alias
- **Serving API:** FastAPI (`app/main.py`) with Pydantic validation & structured JSON logging
- **Container & Orchestration:** `Dockerfile` (`mp198-api:1.0`) and `k8s/` manifests (`mp198-api`, `mp198-svc`)
- **CI:** GitHub Actions (`.github/workflows/ci.yml`) running `pytest`
- **Monitoring & Retraining:** PSI drift check, per-destination MAE, `v2` retrain & promotion rule (`src/mp198/monitor.py`)
