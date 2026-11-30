import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# =====================================
# 1. LOAD DATASET
# =====================================

print("Loading EV Battery Dataset...")

data = pd.read_csv(
    "data/EV_Predictive_Maintenance_Dataset_15min.csv"
)

data.columns = data.columns.str.strip()

data["Timestamp"] = pd.to_datetime(
    data["Timestamp"], errors="coerce"
)

data = data.dropna(subset=["Timestamp"])
data = data.sort_values("Timestamp").reset_index(drop=True)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)

# =====================================
# 2. DATA PREPROCESSING
# =====================================

print("\nPreprocessing Dataset...")

# Convert numeric columns
for col in data.columns:
    if col not in ["Timestamp", "Maintenance_Type"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

# Remove infinite values
data = data.replace([np.inf, -np.inf], np.nan)

# Remove rows without target values
targets = ["SoH", "RUL", "Failure_Probability"]

for target in targets:
    if target not in data.columns:
        raise ValueError(f"Missing target column: {target}")

print("Missing Values:")
print(data[targets].isnull().sum())

# =====================================
# 3. FEATURE SELECTION
# =====================================

excluded_columns = [
    "Timestamp",
    "Maintenance_Type",
    "SoH",
    "RUL",
    "Failure_Probability",
    "TTF",
    "Component_Health_Score"
]

features = [
    col for col in data.columns
    if col not in excluded_columns
    and pd.api.types.is_numeric_dtype(data[col])
]

X = data[features]

print("\nSelected Features:")
print(features)

os.makedirs("models", exist_ok=True)

# =====================================
# 4. MODEL TRAINING FUNCTION
# =====================================

def train_model(target, model_name):

    print(f"\nTraining {model_name}...")

    valid = data[target].notna()

    X_target = X.loc[valid]
    y = data.loc[valid, target]

    if len(y) < 10:
        print(f"Not enough valid rows for {target}")
        return

    # Chronological split: earlier data for training,
    # later data for testing.
    split = int(len(X_target) * 0.8)

    if split == 0 or split == len(X_target):
        print("Not enough data for train/test split.")
        return

    X_train = X_target.iloc[:split]
    X_test = X_target.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", RandomForestRegressor(
            n_estimators=150,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\nModel Performance:")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    # Save model
    joblib.dump(
        {
            "model": model,
            "features": features
        },
        f"models/{model_name}.pkl"
    )

    print(f"{model_name} saved successfully!")

# =====================================
# 5. TRAIN THREE ML MODELS
# =====================================

train_model("SoH", "soh_model")

train_model("RUL", "rul_model")

train_model(
    "Failure_Probability",
    "failure_model"
)
# =====================================
# TARGET DATASET DIAGNOSTICS
# =====================================

print("\n========== TARGET ANALYSIS ==========")

for target in ["SoH", "RUL", "Failure_Probability"]:

    print(f"\nTarget: {target}")

    print("Minimum:", data[target].min())
    print("Maximum:", data[target].max())
    print("Mean:", data[target].mean())
    print("Standard Deviation:", data[target].std())
    print("Unique Values:", data[target].nunique())

    print("Target Distribution:")
    print(data[target].describe())

print("\n========== END OF ANALYSIS ==========")
# =====================================
# 6. COMPLETION
# =====================================

print("\n================================")
print("EV BATTERY ML TRAINING COMPLETED")
print("================================")

print("Check your models folder!")