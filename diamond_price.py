
import os
import pickle
import numpy as np
import pandas as pd

from scipy.stats import randint

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# 1. LOAD DATASET

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

data_path = os.path.join(BASE_DIR, "diamonds.csv")

df = pd.read_csv(data_path)

if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

print("Dataset Loaded Successfully")
print(df.head())

# 2. FEATURES AND TARGET

num_col = ["carat", "depth", "table", "x", "y", "z"]
cat_col = ["cut", "color", "clarity"]

X = df[num_col + cat_col]
y = df["price"]

# 3. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 4. PREPROCESSING

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_col),
        (
            "cat",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ),
            cat_col
        )
    ]
)

# 5. PIPELINE

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42, n_jobs=1))
])

# 6. GRID SEARCH CV

print("\nGridSearchCV Started...")

param_grid = {
    "model__n_estimators": [30, 50],
    "model__max_depth": [10, 15],
    "model__min_samples_split": [2, 5]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring="neg_mean_squared_error",
    n_jobs=1,
    verbose=1
)

grid.fit(X_train, y_train)

grid_model = grid.best_estimator_

grid_pred = grid_model.predict(X_test)

grid_rmse = np.sqrt(mean_squared_error(y_test, grid_pred))
grid_mae = mean_absolute_error(y_test, grid_pred)
grid_r2 = r2_score(y_test, grid_pred)

print("\nGridSearchCV Results")
print("Best Parameters:", grid.best_params_)
print("RMSE:", grid_rmse)
print("MAE:", grid_mae)
print("R2 Score:", grid_r2)

# 7. RANDOMIZED SEARCH CV

print("\nRandomizedSearchCV Started...")

param_dist = {
    "model__n_estimators": randint(20, 60),
    "model__max_depth": [8, 10, 12, 15],
    "model__min_samples_split": randint(2, 8),
    "model__min_samples_leaf": randint(1, 5)
}

random_search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring="neg_mean_squared_error",
    random_state=42,
    n_jobs=1,
    verbose=1
)

random_search.fit(X_train, y_train)

random_model = random_search.best_estimator_

random_pred = random_model.predict(X_test)

random_rmse = np.sqrt(mean_squared_error(y_test, random_pred))
random_mae = mean_absolute_error(y_test, random_pred)
random_r2 = r2_score(y_test, random_pred)

print("\nRandomizedSearchCV Results")
print("Best Parameters:", random_search.best_params_)
print("RMSE:", random_rmse)
print("MAE:", random_mae)
print("R2 Score:", random_r2)

# 8. MODEL COMPARISON

comparison = pd.DataFrame({
    "Model": ["GridSearchCV", "RandomizedSearchCV"],
    "RMSE": [grid_rmse, random_rmse],
    "MAE": [grid_mae, random_mae],
    "R2 Score": [grid_r2, random_r2]
})

print("\nModel Comparison")
print(comparison)

# 9. SELECT BEST MODEL

if grid_rmse <= random_rmse:
    best_model = grid_model
    best_name = "GridSearchCV"
    best_params = grid.best_params_
else:
    best_model = random_model
    best_name = "RandomizedSearchCV"
    best_params = random_search.best_params_

print("\nBest Model:", best_name)

# 10. SAVE BEST MODEL

model_data = {
    "Model": best_model,
    "Model_Name": best_name,
    "Features": num_col + cat_col,
    "Target": "price",
    "Best_Parameters": best_params,
    "RMSE": grid_rmse if best_name == "GridSearchCV" else random_rmse,
    "MAE": grid_mae if best_name == "GridSearchCV" else random_mae,
    "R2_Score": grid_r2 if best_name == "GridSearchCV" else random_r2
}

import joblib

model_path = os.path.join(BASE_DIR, "best_diamond_model.pkl")

joblib.dump(model_data, model_path, compress=3)

with open(model_path, "wb") as file:
    pickle.dump(model_data, file)

print("\nBest Model Saved Successfully!")
print("File:", model_path)
