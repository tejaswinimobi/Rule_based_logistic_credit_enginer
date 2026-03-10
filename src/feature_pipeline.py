import numpy as np
import pandas as pd


def build_features(df, artifact):

    industry_risk_map = artifact["industry_risk_map"]
    global_rate = artifact["global_rate"]
    rare_category_map = artifact["rare_category_map"]
    numeric_bins_map = artifact["numeric_bins_map"]
    numeric_woe_map = artifact["numeric_woe_map"]
    categorical_woe_map = artifact["categorical_woe_map"]
    numeric_cols = artifact["numeric_cols"]
    categorical_cols = artifact["categorical_cols"]

    df = df.copy()

    # =========================
    # INDUSTRY RISK
    # =========================

    if "industry_segment" in df.columns:
        df["industry_risk"] = df["industry_segment"].map(industry_risk_map)
        df["industry_risk"] = df["industry_risk"].fillna(global_rate)

    # =========================
    # NUMERIC CLEANING
    # =========================

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            df[col] = 0

    # =========================
    # RARE CATEGORY GROUPING
    # =========================

    for col in categorical_cols:

        if col not in df.columns:
            df[col] = "Missing"

        rare_values = rare_category_map.get(col, [])
        df[col] = df[col].replace(rare_values, "Other")

    df = df.fillna("Missing")

    df_woe = pd.DataFrame(index=df.index)

    # =========================
    # NUMERIC WOE
    # =========================

    for col in numeric_cols:

        bins = np.array(numeric_bins_map[col])
        woe_map = numeric_woe_map[col]

        binned = pd.cut(df[col], bins=bins, include_lowest=True)
        df_woe[col] = binned.map(woe_map).astype(float)

    # =========================
    # CATEGORICAL WOE
    # =========================

    for col in categorical_cols:

        woe_map = categorical_woe_map[col]
        df_woe[col] = df[col].map(woe_map).astype(float)

    df_woe = df_woe.fillna(0.0)

    return df_woe