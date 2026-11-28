import hashlib
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_file_sha256(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_pipeline(model, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def train_v1(params_path: str = "params.yaml") -> None:
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    data_sha256 = get_file_sha256(params["data"]["raw_train"])
    df = pd.read_csv(params["data"]["clean_train"])

    num_cols = params["model"]["numeric_features"]
    cat_cols = params["model"]["categorical_features"]
    target = params["model"]["target"]
    features = num_cols + cat_cols

    X = df[features]
    y = df[target]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=params["model"]["test_size"],
        random_state=params["model"]["random_state"],
    )

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    candidates = {
        "ridge_alpha_1": Ridge(alpha=1.0),
        "rf_n150_d10": RandomForestRegressor(
            n_estimators=150, max_depth=10, random_state=42
        ),
        "gbr_n150_lr008": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42
        ),
        "gbr_n250_lr005": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    best_mae = float("inf")
    best_run_id = None
    best_model = None
    best_name = None

    for name, est in candidates.items():
        pipe = build_pipeline(est, num_cols, cat_cols)
        with mlflow.start_run(run_name=f"v1_{name}") as run:
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_val)
            mae = float(mean_absolute_error(y_val, preds))

            mlflow.log_param("model_name", name)
            mlflow.log_param("stage", "v1_train")
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_metric("mae_val", mae)

            mlflow.sklearn.log_model(pipe, artifact_path="model")
            print(f"[v1] {name}: mae_val = {mae:.4f} (run_id={run.info.run_id})")

            if mae < best_mae:
                best_mae = mae
                best_run_id = run.info.run_id
                best_model = pipe
                best_name = name

    # Refit best model on full cleaned train.csv for v1 deployment
    best_model.fit(X, y)

    # Register v1 in MLflow Model Registry
    reg_name = params["mlflow"]["registered_model_name"]
    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=reg_name)

    client = MlflowClient()
    client.set_registered_model_alias(reg_name, "champion", mv.version)

    # Save v1 locally for monitor.py
    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, "models/model_v1.joblib")
    joblib.dump(best_model, params["outputs"]["model_path"])

    # Update findings.yaml
    findings_path = Path(params["outputs"]["findings_path"])
    with open(findings_path, "r") as f:
        findings = yaml.safe_load(f)

    findings["tracking"]["experiment_name"] = params["mlflow"]["experiment_name"]
    findings["tracking"]["best_run_id"] = best_run_id
    findings["tracking"]["registered_model_name"] = reg_name
    findings["tracking"]["champion_version"] = int(mv.version)

    with open(findings_path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print(
        f"\nBest v1 model: {best_name} | MAE={best_mae:.4f} | "
        f"run_id={best_run_id} | Registered as {reg_name} v{mv.version} (@champion)"
    )


if __name__ == "__main__":
    train_v1()