"""Clean the public food-delivery data, compare models on a held-out test set, save the best."""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

CATS = ["weather", "traffic", "order_type", "vehicle", "city"]
NUMS = ["distance_km", "order_hour", "prep_min", "rider_age", "rider_rating", "vehicle_condition", "multiple_deliveries", "festival", "weekend"]


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def load(path="data/raw/train.csv"):
    d = pd.read_csv(path)
    d.columns = [c.strip() for c in d.columns]
    for c in [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])]:
        d[c] = d[c].astype(str).str.strip().replace({"NaN": np.nan, "nan": np.nan})
    n0 = len(d)
    y = d["Time_taken(min)"].str.extract(r"(\d+)")[0].astype(float)
    # some coordinates are stored as negatives or zeros: take absolute values, drop impossible points
    for c in ["Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"]:
        d[c] = d[c].abs()
    dist = haversine(d.Restaurant_latitude, d.Restaurant_longitude, d.Delivery_location_latitude, d.Delivery_location_longitude)
    ordered = pd.to_datetime(d["Time_Orderd"], format="%H:%M:%S", errors="coerce")
    picked = pd.to_datetime(d["Time_Order_picked"], format="%H:%M:%S", errors="coerce")
    prep = (picked - ordered).dt.total_seconds() / 60
    prep = prep.where(prep >= 0, prep + 24 * 60)  # order placed before midnight, picked after
    date = pd.to_datetime(d["Order_Date"], format="%d-%m-%Y", errors="coerce")
    X = pd.DataFrame({
        "distance_km": dist.where((dist > 0.1) & (dist < 60)),
        "order_hour": ordered.dt.hour,
        "prep_min": prep,
        "rider_age": pd.to_numeric(d["Delivery_person_Age"], errors="coerce").where(lambda a: a >= 18),  # under-18 riders treated as data errors
        "rider_rating": pd.to_numeric(d["Delivery_person_Ratings"], errors="coerce").where(lambda r: r <= 5),  # ratings above 5 are invalid
        "vehicle_condition": d["Vehicle_condition"],
        "multiple_deliveries": pd.to_numeric(d["multiple_deliveries"], errors="coerce"),
        "festival": (d["Festival"] == "Yes").astype(float),
        "weekend": (date.dt.dayofweek >= 5).astype(float),
        "weather": d["Weatherconditions"].str.replace("conditions ", "", regex=False).replace({"NaN": np.nan}),
        "traffic": d["Road_traffic_density"],
        "order_type": d["Type_of_order"],
        "vehicle": d["Type_of_vehicle"],
        "city": d["City"],
    })
    ok = y.notna() & X.distance_km.notna()
    print(f"rows: {n0}, usable after cleaning: {ok.sum()}")
    return X[ok].reset_index(drop=True), y[ok].reset_index(drop=True)


if __name__ == "__main__":
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    lin = ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), CATS),
                             ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUMS)])
    gb = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), CATS)], remainder="passthrough")
    models = {
        "Baseline (mean)": None,
        "Ridge regression": Pipeline([("p", lin), ("m", Ridge(alpha=1.0))]),
        "Gradient boosting": Pipeline([("p", gb), ("m", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, categorical_features=[0, 1, 2, 3, 4], random_state=42))]),
    }
    res, best, best_mae = {}, None, 1e9
    base = np.full(len(yte), ytr.mean())
    res["Baseline (mean)"] = {"MAE": round(mean_absolute_error(yte, base), 2), "R2": 0.0}
    for k, m in models.items():
        if m is None:
            continue
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        res[k] = {"MAE": round(mean_absolute_error(yte, p), 2), "R2": round(r2_score(yte, p), 3)}
        if res[k]["MAE"] < best_mae:
            best, best_mae, best_name = m, res[k]["MAE"], k
    print(json.dumps(res, indent=1), "best:", best_name)
    best.fit(X, y)  # final fit on all labelled rows
    joblib.dump(best, "models/eta_model.joblib")
    json.dump({"results": res, "best": best_name, "n_rows": int(len(X)), "target_mean": round(float(y.mean()), 1),
               "ranges": {"distance_km": [round(float(X.distance_km.min()), 1), round(float(X.distance_km.max()), 1)]}},
              open("models/metrics.json", "w"), indent=1)
