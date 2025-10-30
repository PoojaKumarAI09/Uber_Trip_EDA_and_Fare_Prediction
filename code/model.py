import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import os

os.makedirs("../results", exist_ok=True)

df = pd.read_csv("../data/uber_trip_data.csv")

X = df[['trip_distance']]
y = df['fare_amount']

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "LinearRegression": LinearRegression(),
    "DecisionTreeRegressor": DecisionTreeRegressor(max_depth=4)
}

with open("../results/model_evaluation.txt","w") as f:
    for name, model in models.items():
        model.fit(Xtr, ytr)
        ypred = model.predict(Xte)
        rmse = np.sqrt(mean_squared_error(yte, ypred))
        r2 = r2_score(yte, ypred)
        f.write(f"{name}: RMSE={rmse:.2f}, R²={r2:.3f}\n")

print("\n✅ Model Evaluation Saved in results/model_evaluation.txt")
