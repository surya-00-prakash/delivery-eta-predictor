# 📦 Food Delivery ETA Predictor (India)

**▶ [Try the live app](https://surya-delivery-eta.streamlit.app)** · by Surya Prakash

Predicts food delivery time in minutes once the rider has picked up the order. Python, pandas, scikit-learn, Streamlit.

## Data
Public Kaggle dataset: *Food Delivery Dataset* (Gaurav Malik), 45,593 labelled orders from Indian cities. The raw file is not stored here (see `data/raw/README.md`). It is a public benchmark dataset and I cannot verify how it was collected, so treat it as realistic rather than as proven company data. It is messy, which is why the cleaning matters:
- text-coded numbers (`"(min) 24"`), padded strings and `NaN` written as text
- coordinates stored as negatives or zeros (fixed with absolute values; distance computed with the haversine formula)
- 53 riders rated above 5 and riders under 18 (treated as invalid, set to missing and imputed)
- missing weather, traffic, city and rider details (imputed inside the model pipeline)

## Results (20% hold-out set, never seen in training)
| Model | MAE (min) | R² |
|---|---|---|
| Plain average | 7.58 | 0.00 |
| Ridge regression | 4.80 | 0.58 |
| **Gradient boosting (chosen)** | **3.11** | **0.83** |

The final model is refit on all 45,593 orders for the app.

## What drives delivery time
Permutation importance (minutes of error added when a feature is shuffled): weather 2.1, traffic 2.0, distance 1.5, rider age 1.4, rider rating 1.2, vehicle condition 1.0.

## Limits (be honest about these)
- Rider age and rating ranking this high looks like a pattern in this dataset, not a real-world cause. I would not trust it without checking on company data.
- Prep time is only known at pickup, so this predicts ETA after pickup, not at checkout.
- One random train/test split, no time-based validation: the data has about 6 weeks of orders.
- Weather categories such as "Sandstorms" in every city look unusual, another reason to treat the data as a benchmark.

## Run it
```bash
pip install -r requirements.txt
# download train.csv into data/raw/ (see data/raw/README.md)
python src/train.py        # cleans, compares models, saves models/eta_model.joblib
streamlit run app.py
```
