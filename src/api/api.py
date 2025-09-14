import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI()


booster = xgb.Booster()
booster.load_model('src/models/XGBoost_updated.json')


feature_names = [
    'visit_number', 'utm_source', 'device_category', 'geo_city',
    'day_of_week', 'hour_of_day', 'is_weekend',
    'events_per_session', 'avg_event_value'
]


class SessionFeatures(BaseModel):
    visit_number: int
    utm_source: str
    device_category: str
    geo_city: str
    day_of_week: int
    hour_of_day: int
    is_weekend: int
    events_per_session: float
    avg_event_value: float


@app.get('/status')
def status():
    return {'status': "I'm ok"}


@app.post('/predict')
def predict(features: SessionFeatures):
    df = pd.DataFrame([features.dict()])

    df = pd.get_dummies(df)
    df = df.reindex(columns=feature_names, fill_value=0)
    dmatrix = xgb.DMatrix(df)
    proba = booster.predict(dmatrix)[0]

    return {
        'probability': round(float(proba), 4),
        'subscribed': int(proba > 0.5)
    }
