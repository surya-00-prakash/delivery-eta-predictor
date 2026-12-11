import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Delivery ETA Predictor | Surya Prakash", page_icon="📦")
st.title("📦 Delivery ETA Predictor (India)")
st.caption("pandas + scikit-learn model trained on the Kaggle 'Delivery Logistics Dataset (India)' (25,000 synthetic records).")

@st.cache_resource
def load():
    try:
        return joblib.load("models/eta_model.joblib"), json.load(open("models/metrics.json"))
    except Exception:  # model file missing or saved with another scikit-learn version: retrain
        import subprocess, sys
        subprocess.run([sys.executable, "src/train.py"], check=True)
        return joblib.load("models/eta_model.joblib"), json.load(open("models/metrics.json"))

model, metrics = load()

c1, c2 = st.columns(2)
distance = c1.slider("Distance (km)", 1.0, 300.0, 50.0, 1.0)
weight = c2.slider("Package weight (kg)", 0.2, 50.0, 5.0, 0.2)
weather = c1.selectbox("Weather", ["clear", "cold", "hot", "foggy", "rainy", "stormy"])
mode = c2.selectbox("Delivery mode", ["express", "same day", "standard", "two day"], index=2)
vehicle = c1.selectbox("Vehicle", ["bike", "ev bike", "scooter", "van", "ev van", "truck"])
region = c2.selectbox("Region", ["north", "south", "east", "west", "central"])
partner = c1.selectbox("Delivery partner", ["delhivery", "blue dart", "ekart", "dhl", "fedex", "shadowfax", "xpressbees", "amazon logistics", "ecom express"])
package = c2.selectbox("Package type", ["electronics", "groceries", "clothing", "documents", "cosmetics", "pharmacy", "fragile items", "furniture", "automobile parts"])

if st.button("Predict ETA", type="primary"):
    row = pd.DataFrame([{
        "delivery_partner": partner, "package_type": package, "vehicle_type": vehicle,
        "delivery_mode": mode, "region": region, "weather_condition": weather,
        "distance_km": distance, "package_weight_kg": weight}])
    eta = max(float(model.predict(row)[0]), 0.5)
    mae = metrics["results"][metrics["best"]]["MAE_hours"]
    st.success(f"Estimated delivery time: **{eta:.1f} hours**")
    st.write(f"Likely window: **{max(eta - mae, 0):.1f} – {eta + mae:.1f} h** (±{mae} h typical error)")

with st.expander("Model performance"):
    st.write(f"Best model: **{metrics['best']}**")
    st.dataframe(pd.DataFrame(metrics["results"]).T)
