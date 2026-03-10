import pickle
import pandas as pd
import numpy as np

from src.feature_pipeline import build_features


# ==========================
# LOAD MODEL ARTIFACT
# ==========================

with open("model/credit_risk_model.pkl", "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
thresholds = artifact["thresholds"]


# ==========================
# SCORING FUNCTION
# ==========================

def score_customer(df):

    df_features = build_features(df, artifact)

    probs = model.predict_proba(df_features)[:, 1]

    prob_percent = np.round(probs * 100, 2)

    p95 = thresholds["p95"]
    p80 = thresholds["p80"]
    p50 = thresholds["p50"]

    def assign_tier(p):

        if p >= p95:
            return "Toxic"
        elif p >= p80:
            return "Subprime"
        elif p >= p50:
            return "Standard"
        else:
            return "Prime"

    tiers = [assign_tier(p) for p in probs]

    return pd.DataFrame({
        "probability_percent": prob_percent,
        "probability_raw": probs,
        "risk_tier": tiers
    })