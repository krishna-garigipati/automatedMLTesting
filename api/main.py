from fastapi import FastAPI
from pydantic import BaseModel
import time
import uuid
import random
import joblib
import os
from sqlalchemy import create_engine, Column, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

app = FastAPI()

# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./ab_test_logs.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class PredictionLog(Base):
    __tablename__ = "predictions"
    request_id = Column(String, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    model_variant = Column(String)
    input_features = Column(String)
    prediction = Column(Float)
    latency_ms = Column(Float)


Base.metadata.create_all(bind=engine)

# Load models
models = {}
model_paths = {"A": "../models/model_A.pkl", "B": "../models/model_B.pkl"}
for variant, path in model_paths.items():
    try:
        models[variant] = joblib.load(path)
        print(f"Loaded model {variant} from {path}")
    except FileNotFoundError:
        print(f"Model file {path} not found for variant {variant}")
        models[variant] = None


class PredictionRequest(BaseModel):
    features: list[float]


@app.post("/predict")
async def predict(request: PredictionRequest):
    start_time = time.time()
    request_id = str(uuid.uuid4())

    # Traffic splitting (50/50)
    model_variant = "A" if random.random() < 0.5 else "B"
    model = models.get(model_variant)

    if not model:
        return {"error": f"Model variant {model_variant} not loaded"}

    # Perform prediction (use predict_proba for probability)
    prediction_proba = model.predict_proba([request.features])[0][
        1
    ]  # Probability of positive class

    latency_ms = (time.time() - start_time) * 1000

    # Log to database
    db = SessionLocal()
    log_entry = PredictionLog(
        request_id=request_id,
        timestamp=datetime.utcnow(),
        model_variant=model_variant,
        input_features=str(request.features),
        prediction=prediction_proba,
        latency_ms=latency_ms,
    )
    db.add(log_entry)
    db.commit()
    db.close()

    return {
        "request_id": request_id,
        "model_variant": model_variant,
        "prediction": prediction_proba,
        "latency_ms": latency_ms,
    }
