import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data"):
            log_obj.update(record.extra_data)
        return json.dumps(log_obj)


logger = logging.getLogger("mp101_api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logger.handlers = [handler]

app = FastAPI(title="MP101 Bhopal Electricity Predictor")

MODEL_PATH = Path("models/model.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class PredictRequest(BaseModel):
    rooms: float
    members: float
    ac_hours_per_day: float
    avg_temp_c: float = Field(..., le=65, description="Average monthly temperature in C (max 65)")
    house_area_sqft: float
    solar_kw: float = Field(..., ge=0, description="Rooftop solar capacity in kW (min 0)")
    connection: str
    feeder: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    df = pd.DataFrame([req.model_dump()])
    pred = float(model.predict(df)[0]) if model is not None else 0.0
    result = round(pred, 2)

    logger.info(
        "prediction_served",
        extra={
            "extra_data": {
                "feeder": req.feeder,
                "connection": req.connection,
                "prediction_kwh": result,
            }
        },
    )
    return {"prediction": result}