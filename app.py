import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Delivery ETA Predictor | Surya Prakash", page_icon="📦")
st.title("📦 Food Delivery ETA Predictor (India)")
st.caption("Gradient-boosting model trained on a public Kaggle food-delivery dataset (45,593 orders). Predicts delivery time in minutes once the rider has picked up the order.")


@st.cache_resource
def load():
    return joblib.load("models/eta_model.joblib"), json.load(open("models/metrics.json"))


model, metrics = load()
r = metrics["results"]
c1, c2, c3 = st.columns(3)
c1.metric("Model error (MAE)", f"{r[metrics['best']]['MAE']} min", help="Average miss on 20% of orders the model never saw")
c2.metric("Plain-average error", f"{r['Baseline (mean)']['MAE']} min")
c3.metric("R²", r[metrics["best"]]["R2"])

a, b = st.columns(2)
distance = a.slider("Distance restaurant → customer (km)", 1.5, 21.0, 8.0, 0.5)
hour = b.slider("Hour order was placed", 0, 23, 19)
prep = a.slider("Restaurant prep time (min)", 5, 15, 10)
weather = b.selectbox("Weather", ["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"])
traffic = a.selectbox("Road traffic", ["Low", "Medium", "High", "Jam"], index=1)
city = b.selectbox("City type", ["Metropolitian", "Urban", "Semi-Urban"])
vehicle = a.selectbox("Vehicle", ["motorcycle", "scooter", "electric_scooter", "bicycle"])
order_type = b.selectbox("Order type", ["Meal", "Snack", "Drinks", "Buffet"])
multi = a.selectbox("Other orders on the same ride", [0, 1, 2, 3])
vcond = b.selectbox("Vehicle condition (0 = best)", [0, 1, 2, 3], index=1)
age = a.slider("Rider age", 18, 50, 30)
rating = b.slider("Rider rating", 1.0, 5.0, 4.6, 0.1)
festival = a.checkbox("Festival day")
weekend = b.checkbox("Weekend")

x = pd.DataFrame([{"distance_km": distance, "order_hour": hour, "prep_min": prep, "rider_age": age, "rider_rating": rating,
                   "vehicle_condition": vcond, "multiple_deliveries": multi, "festival": float(festival), "weekend": float(weekend),
                   "weather": weather, "traffic": traffic, "order_type": order_type, "vehicle": vehicle, "city": city}])
pred = float(model.predict(x)[0])
st.subheader(f"Predicted delivery time: {pred:.0f} minutes")
st.caption(f"Typical error is about ±{r[metrics['best']]['MAE']:.0f} min. Dataset limits: see the README.")
