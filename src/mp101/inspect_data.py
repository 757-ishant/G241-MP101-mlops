import pandas as pd
import numpy as np
import yaml


def inspect_all_issues(params_path: str = "params.yaml") -> None:
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    train = pd.read_csv(params["data"]["raw_train"])
    later = pd.read_csv(params["data"]["raw_later"])
    holdout = pd.read_csv(params["data"]["holdout_features"])
    num_cols = params["model"]["numeric_features"]

    # 1. Leaking column
    extra_cols = set(train.columns) - set(holdout.columns) - {params["model"]["target"]}
    print("1. Leaking columns:", extra_cols if extra_cols else "None (False)")

    # 2. Unit mixup (grouped by feeder)
    print("\n2. Unit mixup check (median by feeder):")
    for col in num_cols:
        meds = train.groupby("feeder")[col].median()
        ratio = meds.max() / max(meds.min(), 1e-9)
        if ratio > 3:
            print(f"   FOUND in {col}: ratio={ratio:.4f}\n{meds}")

    # 3. Sentinel value
    print("\n3. Sentinel value check (negative or impossible values):")
    for col in num_cols:
        neg = (train[col] < 0).sum()
        if neg > 0:
            vals = train.loc[train[col] < 0, col].value_counts().to_dict()
            print(f"   FOUND in {col}: {vals}")

    # 4. Duplicate rows
    dup_count = int(train.duplicated().sum())
    print(f"\n4. Duplicate rows: {dup_count}")

    # 5. Stuck sensor
    print("\n5. Stuck sensor check:")
    t_sorted = train.sort_values("date")
    for col in num_cols:
        daily = t_sorted.groupby("date")[col].agg(["nunique", "min"])
        stuck = daily[daily["nunique"] == 1]
        if len(stuck) >= 5:
            val = stuck["min"].mode()[0]
            stuck_days = stuck[stuck["min"] == val]
            print(
                f"   FOUND in {col}: value={val}, "
                f"start={stuck_days.index.min()}, end={stuck_days.index.max()}, "
                f"days={len(stuck_days)}"
            )

    # 6. Target typos (10x jump)
    target = params["model"]["target"]
    top_vals = sorted(train[target].tolist(), reverse=True)[:10]
    print(f"\n6. Target typos check (top 10 {target}): {top_vals}")

    # 7. Spelling variants
    print("\n7. Spelling variants check:")
    for col in params["model"]["categorical_features"]:
        train_vals = sorted(train[col].unique().tolist())
        later_vals = sorted(later[col].unique().tolist())
        print(f"   {col}: train={train_vals} | later={later_vals}")


if __name__ == "__main__":
    inspect_all_issues()