
import os
import joblib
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
model_path = os.path.join(BASE_DIR, "best_diamond_model.pkl")

df = pd.read_csv(data_path)

if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

print("Dataset Loaded Successfully")

# 2. FEATURES AND TARGET

num_col = ["carat", "depth", "table", "x", "y", "z"]
cat_col = ["cut", "color", "clarity"]

X = df[num_col + cat_col]
y = df["price"]

# 3. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. PREPROCESSING

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_col),
    ("cat", OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ), cat_col)
])

# 5. PIPELINE

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=1
    ))
])

# 6. GRID SEARCH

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

print("Grid RMSE:", grid_rmse)
print("Grid MAE:", grid_mae)
print("Grid R2:", grid_r2)

# 7. RANDOMIZED SEARCH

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

print("Random RMSE:", random_rmse)
print("Random MAE:", random_mae)
print("Random R2:", random_r2)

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
    best_rmse = grid_rmse
    best_mae = grid_mae
    best_r2 = grid_r2
    best_params = grid.best_params_
else:
    best_model = random_model
    best_name = "RandomizedSearchCV"
    best_rmse = random_rmse
    best_mae = random_mae
    best_r2 = random_r2
    best_params = random_search.best_params_

print("\nBest Model:", best_name)

# 10. SAVE COMPRESSED MODEL

joblib.dump(
    best_model,
    model_path,
    compress=9
)

# 11. FILE SIZE

size_mb = os.path.getsize(model_path) / (1024 * 1024)

print("\nBest Model Saved Successfully!")
print("Model:", model_path)
print("File Size:", round(size_mb, 2), "MB")
print("RMSE:", best_rmse)
print("MAE:", best_mae)
print("R2 Score:", best_r2)

if size_mb > 25:
    print("WARNING: Model is still larger than 25 MB.")
else:
    print("Model is below 25 MB.")
