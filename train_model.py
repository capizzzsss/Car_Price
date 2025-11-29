"""
train_model.py
Robust training script:
 - build features CarBrand, CarModel (safe)
 - pipeline with OneHotEncoder (handle_unknown='ignore')
 - supports sklearn >=1.4 (sparse_output) and older (sparse)
 - saves pipeline with joblib to model_car_price.pkl
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import sklearn

INPUT_CSV = "CarPrice_Assignment.csv"
OUTPUT_MODEL = "model_car_price.pkl"
RANDOM_STATE = 42

print("Loading CSV:", INPUT_CSV)
df = pd.read_csv(INPUT_CSV)

# Ensure CarName is string
df["CarName"] = df["CarName"].astype(str)

# Extract brand (first token) and model (rest)
df["CarBrand"] = df["CarName"].apply(lambda s: s.split()[0].title() if isinstance(s, str) and s.strip() else "Unknown")
df["CarModel"] = df["CarName"].apply(lambda s: " ".join(s.split()[1:]).title() if isinstance(s, str) and len(s.split())>1 else "Unknown")

# Create synthetic 'year' (optional) - if you have real year replace this
# We create a reasonable synthetic year using symboling as proxy; it's okay if you don't want year
df["year"] = 2024 - df["symboling"].fillna(0).astype(int) * 2

# Features we will use (keputusan: keep simple and reliable)
FEATURES = ["CarBrand", "CarModel", "year", "enginesize", "curbweight"]
TARGET = "price"

# Drop rows missing target and numeric features
df = df.dropna(subset=[TARGET])
df = df.dropna(subset=["enginesize", "curbweight"])

X = df[FEATURES].copy()
y = df[TARGET].astype(float).copy()

print("Number of training rows:", len(X))

# OneHotEncoder parameter compatibility
ohe_kwargs = {}
ver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
if ver >= (1, 4):
    ohe_kwargs["sparse_output"] = False
else:
    ohe_kwargs["sparse"] = False

ohe = OneHotEncoder(handle_unknown="ignore", **ohe_kwargs)

# ColumnTransformer (categoricals -> OHE; numerical passthrough)
categorical_cols = ["CarBrand", "CarModel"]
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", ohe, categorical_cols)
    ],
    remainder="passthrough"
)

pipe = Pipeline([
    ("preproc", preprocessor),
    ("rf", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1))
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

print("Fitting pipeline...")
pipe.fit(X_train, y_train)

# Save model
joblib.dump(pipe, OUTPUT_MODEL)
print(f"Model saved to {OUTPUT_MODEL}")

# Quick eval
# Quick eval
from math import sqrt

y_pred = pipe.predict(X_test)
print("R2 (test):", r2_score(y_test, y_pred))
print("RMSE (test):", sqrt(mean_squared_error(y_test, y_pred)))

