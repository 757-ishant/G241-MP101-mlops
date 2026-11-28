import hashlib
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_file_sha256(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / len(expected), 1e-6, None)
    act_pct = np.clip(act_counts / len(actual), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def build_v2_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=250, learning_rate=0.05, max_depth=4, random_state=42
                ),
            ),
        ]
    )


def run_monitoring_and_retrain(params_path: str = "params.yaml") -> None:
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    data_sha256 = get_file_sha256(params["data"]["raw_train"])
    train_df = pd.read_csv(params["data"]["clean_train"])
    later_df = pd.read_csv(params["data"]["raw_later"])
    holdout_df = pd.read_csv(params["data"]["holdout_features"])

    num_cols = params["model"]["numeric_features"]
    cat_cols = params["model"]["categorical_features"]
    target = params["model"]["target"]
    features = num_cols + cat_cols

    v1_model = joblib.load("models/model_v1.joblib")

    # 1. PSI for every numeric column (cleaned train vs later, 10 bins)
    psi_scores = {
        col: round(
            compute_psi(
                train_df[col].values,
                later_df[col].values,
                bins=params["monitoring"]["psi_bins"],
            ),
            4,
        )
        for col in num_cols
    }
    most_drifted = max(psi_scores, key=psi_scores.get)
    print("PSI scores:", psi_scores)
    print("Most drifted feature:", most_drifted)

    # 2. v1 MAE on later.csv per feeder
    mae_by_group = {}
    for feeder_val in ["Feeder-1", "Feeder-2", "Feeder-3"]:
        sub = later_df[later_df["feeder"] == feeder_val]
        preds = v1_model.predict(sub[features])
        mae_by_group[feeder_val] = round(
            float(mean_absolute_error(sub[target], preds)), 4
        )
    worst_group = max(mae_by_group, key=mae_by_group.get)
    print("MAE by feeder:", mae_by_group)
    print("Worst served group:", worst_group)

    # 3. Sort later.csv by date, split 70% / 30%
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * params["monitoring"]["retrain_split"])
    later_train = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    retrain_df = pd.concat([train_df, later_train], ignore_index=True)

    # Retrain v2 and log to MLflow
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    v2_model = build_v2_pipeline(num_cols, cat_cols)
    with mlflow.start_run(run_name="v2_retrained") as run:
        v2_model.fit(retrain_df[features], retrain_df[target])

        mae_v1_check = round(
            float(
                mean_absolute_error(
                    later_check[target], v1_model.predict(later_check[features])
                )
            ),
            4,
        )
        mae_v2_check = round(
            float(
                mean_absolute_error(
                    later_check[target], v2_model.predict(later_check[features])
                )
            ),
            4,
        )

        mlflow.log_param("stage", "v2_retrain")
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_metric("mae_v1_check", mae_v1_check)
        mlflow.log_metric("mae_v2_check", mae_v2_check)
        mlflow.sklearn.log_model(v2_model, artifact_path="model")
        v2_run_id = run.info.run_id

    # Register v2 as version 2
    reg_name = params["mlflow"]["registered_model_name"]
    mv2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=reg_name)

    # 4. Promotion rule: promote v2 only if MAE is at least 12% lower than v1
    improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
    threshold = params["monitoring"]["promotion_threshold"]
    client = MlflowClient()

    if improvement >= threshold:
        decision = "promote"
        champion_version = int(mv2.version)
        champion_model = v2_model
        client.set_registered_model_alias(reg_name, "champion", mv2.version)
    else:
        decision = "keep"
        champion_version = 1
        champion_model = v1_model
        client.set_registered_model_alias(reg_name, "champion", "1")

    print(
        f"Check MAE -> v1: {mae_v1_check}, v2: {mae_v2_check} "
        f"(improvement: {improvement*100:.2f}%) => Decision: {decision} (champion v{champion_version})"
    )

    # Save champion model for FastAPI
    joblib.dump(champion_model, params["outputs"]["model_path"])

    # 5. Predict holdout_features.csv
    holdout_preds = champion_model.predict(holdout_df[features])
    out_pred_path = Path(params["outputs"]["holdout_predictions"])
    out_pred_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"record_id": holdout_df["record_id"], "prediction": np.round(holdout_preds, 2)}
    ).to_csv(out_pred_path, index=False)
    print(f"Saved {len(holdout_preds)} holdout predictions to {out_pred_path}")

    # 6. Update reports/findings.yaml
    findings_path = Path(params["outputs"]["findings_path"])
    with open(findings_path, "r") as f:
        findings = yaml.safe_load(f)

    findings["tracking"]["champion_version"] = champion_version
    findings["monitoring"]["psi"] = psi_scores
    findings["monitoring"]["most_drifted_feature"] = most_drifted
    findings["monitoring"]["mae_by_group"] = mae_by_group
    findings["monitoring"]["worst_served_group"] = worst_group
    findings["monitoring"]["mae_v1_on_check"] = mae_v1_check
    findings["monitoring"]["mae_v2_on_check"] = mae_v2_check
    findings["monitoring"]["decision"] = decision

    with open(findings_path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print(f"Updated {findings_path} completely.")


if __name__ == "__main__":
    run_monitoring_and_retrain()
    