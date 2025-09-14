
## Project Description

The goal of this project is to build a model that predicts whether a user will perform a target action on the `SberAutoSubscription` website.

---

## Important Project Files

- `01_EDA.ipynb` — exploratory data analysis: cleaning, initial analysis, visualizations.
- `02_Feature_Engineering.ipynb` — feature preparation, encoding, scaling, new feature generation.
- `03_Model_Training.ipynb` — model training, hyperparameter tuning, quality assessment, interpretation.
- `XGBoost_updated.json` — final serialized XGBoost booster model.
- `api.py` — FastAPI application for inference (prediction).
- `requirements.txt`

## ML Task

Task: binary classification — predict whether a user will perform the target action (e.g., subscription request or call).

**Quality Metric:** ROC-AUC (~0.65+ target benchmark).

---

## Main Steps

### 1. EDA
- Data cleaning: duplicates removed, missing values handled.
- Feature exploration: distributions, correlations.

### 2. Feature Engineering
- Encoding categorical features (OneHot/Label).
- Generating binary flags (e.g., `is_target`).
- Processing temporal and geographic features.

### 3. Modeling
- Training XGBoost with parameter tuning.
- Cross-validation by ROC-AUC.
- Interpretation via `feature importance`.

### 4. API
- Final model wrapped in FastAPI.
- Endpoint `POST /predict` — accepts JSON, returns 0/1.

---

## How to Run

### 1. Install dependencies

    pip install -r requirements.txt

### 2. Start the API

    uvicorn src.api.api:app --reload

### 3. Make a request
```
{
  "visit_number": 5,
  "utm_source": "yandex",
  "device_category": "desktop",
  "geo_city": "Moscow",
  "day_of_week": 2,
  "hour_of_day": 14,
  "is_weekend": 0,
  "events_per_session": 4.5,
  "avg_event_value": 2.1
}
```