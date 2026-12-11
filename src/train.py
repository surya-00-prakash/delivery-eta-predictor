"""Train and compare models on the Kaggle India delivery logistics data, save the best."""
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "delivery_time_hours"
CATS = ["delivery_partner", "package_type", "vehicle_type", "delivery_mode", "region", "weather_condition"]

df = pd.read_csv("data/deliveries.csv")
X, y = df.drop(columns=TARGET), df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATS)], remainder="passthrough")
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}
results, best_mae = {}, 1e9
for name, m in models.items():
    pipe = Pipeline([("pre", pre), ("model", m)]).fit(X_tr, y_tr)
    p = pipe.predict(X_te)
    mae = mean_absolute_error(y_te, p)
    results[name] = {"MAE_hours": round(mae, 2), "RMSE_hours": round(root_mean_squared_error(y_te, p), 2), "R2": round(r2_score(y_te, p), 3)}
    print(name, results[name])
    if mae < best_mae:
        best, best_mae, best_name = pipe, mae, name

joblib.dump(best, "models/eta_model.joblib")
json.dump({"best": best_name, "results": results}, open("models/metrics.json", "w"), indent=2)
print("Saved best:", best_name)
