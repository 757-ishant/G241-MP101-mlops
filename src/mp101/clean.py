from pathlib import Path
import pandas as pd
import numpy as np
import yaml


def clean_training_data(params_path: str = "params.yaml") -> pd.DataFrame:
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    df = pd.read_csv(params["data"]["raw_train"])
    cfg = params["cleaning"]

    # 1. Remove exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Fix unit mixup: Feeder-2 house_area_sqft was recorded in sq m (factor 0.0929)
    mask_unit = df["feeder"] == cfg["unit_mixup_group"]
    df.loc[mask_unit, cfg["unit_mixup_col"]] = (
        df.loc[mask_unit, cfg["unit_mixup_col"]] / cfg["unit_mixup_factor"]
    ).round(0)

    # 3. Fix sentinel value: rooms == -1 -> replace with NaN and impute with median
    mask_sent = df[cfg["sentinel_col"]] == cfg["sentinel_value"]
    df.loc[mask_sent, cfg["sentinel_col"]] = np.nan
    df[cfg["sentinel_col"]] = df[cfg["sentinel_col"]].fillna(
        df[cfg["sentinel_col"]].median()
    )

    # 4. Fix stuck sensor: ac_hours_per_day stuck at 8.5 from 2026-04-16 to 2026-05-01
    mask_stuck = (df["date"] >= cfg["stuck_start_date"]) & (
        df["date"] <= cfg["stuck_end_date"]
    )
    df.loc[mask_stuck, cfg["stuck_col"]] = np.nan
    df[cfg["stuck_col"]] = df[cfg["stuck_col"]].fillna(df[cfg["stuck_col"]].median())

    out_path = Path(params["data"]["clean_train"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved cleaned data to {out_path} with shape {df.shape}")
    return df


if __name__ == "__main__":
    clean_training_data()