import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
    "http://localhost:10000",
    "http://127.0.0.1:10000",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:63342",
    "http://127.0.0.1:63342",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class F1PredictRequest(BaseModel):
    driver_circuit_best: float
    circuit_altitude: float
    circuit_id: int
    month: int


class F1PredictResponse(BaseModel):
    q3_sec: float


@app.post("/api/f1-predict", response_model=F1PredictResponse)
async def predict_q3(request: F1PredictRequest):
    """F1 Q3 랩타임 예측"""
    print(request)
    model = joblib.load('xgb_f1_model.pkl')
    scaler = joblib.load('scaler_f1.pkl')

    X = [[request.driver_circuit_best, request.circuit_altitude, request.circuit_id, request.month]]
    X = np.array(X, dtype=float)
    X[:, 2:4] = scaler.transform(X[:, 2:4])

    pred_log = model.predict(X)
    return {"q3_sec": float(np.expm1(pred_log[0]))}


@app.get("/")
async def root():
    return {"message": "F1 Q3 Predictor"}
