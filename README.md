# G241 — MP101 Bhopal Electricity Use MLOps Pipeline

End-to-end MLOps regression pipeline for predicting monthly household electricity consumption (kWh) in Bhopal, evaluated using **Mean Absolute Error (MAE)**.

## Project Architecture

1. **Data Forensics, Cleaning & Versioning (DVC)**
   - Inspects and cleans raw electricity usage datasets (`train.csv`, `later.csv`) across 7 data quality issues.
   - Tracks raw datasets with DVC (`.dvc/`).
   - Scripts: `src/mp101/inspect_data.py`, `src/mp101/clean.py`

2. **Experiment Tracking & Model Registry (MLflow)**
   - Logs experiments, parameters, MAE metrics, and artifacts to a local SQLite backend (`sqlite:///mlflow.db`).
   - Registers the best-performing model (`mp101-units-predictor`) with the `@champion` alias.
   - Best initial (`v1`) model: `ridge_alpha_1` (`MAE = 22.1094`).
   - Script: `src/mp101/train.py`

3. **Drift Monitoring & Automated Retraining**
   - Computes 10-bin **Population Stability Index (PSI)** across numerical features to detect covariate drift (most drifted feature: `avg_temp_c`, `PSI = 6.6048`).
   - Evaluates slice performance by feeder (worst served group: `Feeder-1`, `MAE = 230.0333`).
   - Retrains on a 70/30 split of recent data and applies a **12% MAE improvement** promotion rule:
     - `v1` Check MAE: `85.849` → `v2` Check MAE: `46.2477` (**46.13% improvement** → promoted to `v4 @champion`).
   - Generates 250 holdout predictions in `predictions/holdout_predictions.csv` and updates `reports/findings.yaml`.
   - Script: `src/mp101/monitor.py`

4. **Serving, Validation, Containerization & CI**
   - **FastAPI Service (`app/main.py`):** Exposes `GET /health` and `POST /predict` with Pydantic validation (`avg_temp_c <= 65`, `solar_kw >= 0`, returning HTTP `422` on invalid inputs) and structured single-line JSON logging to `stdout`.
   - **Automated Tests (`tests/test_api.py`):** 4 `pytest` tests covering health checks, valid predictions, and `422` schema validation.
   - **Docker & Kubernetes:** Production `Dockerfile`, `.dockerignore`, and Kubernetes manifests (`k8s/deployment.yaml` with 2 replicas + readiness/liveness probes, `k8s/service.yaml`).
   - **GitHub Actions CI (`.github/workflows/ci.yml`):** Automatically installs dependencies and runs `pytest -v` on every push to `main`.

---

## Repository Structure

```text
G241-MP101-mlops/
├── .github/workflows/ci.yml       # GitHub Actions CI workflow
├── app/main.py                    # FastAPI prediction service & JSON logging
├── data/raw/                      # DVC-tracked raw data pointers & holdout features
├── k8s/                           # Kubernetes Deployment & Service manifests
├── models/model.joblib            # Champion serialized model pipeline
├── predictions/                   # Holdout predictions CSV
├── reports/findings.yaml          # Structured forensics, tracking & monitoring report
├── src/mp101/                     # Inspection, cleaning, training & monitoring scripts
├── tests/test_api.py              # Pytest API test suite
├── Dockerfile                     # Container build specification
├── .dockerignore
├── mlflow.db                      # MLflow tracking & registry database
├── params.yaml                    # Pipeline parameters
└── requirements.txt               # Python dependencies
