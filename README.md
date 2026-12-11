# 📦 Delivery ETA Predictor

**▶ [Try the live app](https://surya-delivery-eta.streamlit.app)**

Predict last-mile **delivery time (ETA)** in hours using Python, pandas, scikit-learn and Streamlit.

> ⚠️ Data: Kaggle *Delivery Logistics Dataset (India – Multi-Partner)* by Kundan Bedmutha (CC BY 4.0). It is **synthetically generated**, so results show the pipeline, not real-world accuracy. Replace `data/deliveries.csv` with your own anonymized data (same columns) to retrain.

## Features used
`delivery_partner`, `package_type`, `vehicle_type`, `delivery_mode`, `region`, `weather_condition`, `distance_km`, `package_weight_kg` → predicts `delivery_time_hours`

## Results (20% hold-out test set)
| Model | MAE (h) | RMSE (h) | R² |
|---|---|---|---|
| **Linear Regression** | **1.28** | **1.62** | **0.728** |
| Random Forest | 1.31 | 1.65 | 0.717 |
| Gradient Boosting | 1.28 | 1.63 | 0.727 |

Most of the signal is distance and weather; the rest of the data is largely noise, so all models land close together.

## Run it
```bash
pip install -r requirements.txt
python src/train.py           # train + save models/eta_model.joblib
streamlit run app.py          # open the web app
```

## Project structure
```
app.py                # Streamlit web app
src/train.py          # model comparison + saving best model
data/deliveries.csv   # dataset
models/               # trained model + metrics.json
```

## Next steps
- Retrain on real, anonymized hub data
- Add feature-importance chart and pincode-level features
- Deploy on Streamlit Community Cloud

Built by Chandra Prakash.
