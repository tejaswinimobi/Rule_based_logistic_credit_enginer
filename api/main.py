from fastapi import FastAPI
import pandas as pd

from api.schema import CreditInput
from src.scoring import score_customer

app = FastAPI(title="Credit Risk Model API")


@app.get("/")
def home():
    return {"message": "Credit Risk Model API Running"}


@app.post("/score")
def score(data: CreditInput):

    df = pd.DataFrame([data.dict()])

    result = score_customer(df)

    return {
        "default_probability_percent": float(result["probability_percent"][0]),
        "default_probability_raw": float(result["probability_raw"][0]),
        "risk_tier": result["risk_tier"][0]
    }