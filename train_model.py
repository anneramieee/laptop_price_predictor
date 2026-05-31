import pandas as pd
import joblib
import os
import re
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# =========================
# 1. LOAD DATASET
# =========================
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "dataset", "laptop_price.csv")

df = pd.read_csv(data_path, encoding="latin1")

# =========================
# 2. TARGET VARIABLE
# =========================
EUR_TO_PHP = 60
df["Price_PHP"] = df["Price_euros"] * EUR_TO_PHP

# =========================
# 3. FEATURE ENGINEERING
# =========================

df["Ram"] = df["Ram"].astype(str).str.replace("GB", "", regex=False)
df["Ram"] = pd.to_numeric(df["Ram"], errors="coerce")

df["Weight"] = df["Weight"].astype(str).str.replace("kg", "", regex=False)
df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce")

def extract_cpu(text):
    text = str(text).lower()
    score = 1

    if "i9" in text: score = 5
    elif "i7" in text: score = 4
    elif "i5" in text: score = 3
    elif "i3" in text: score = 2

    if "ryzen 9" in text:
        score = 5
    elif "ryzen 7" in text:
        score = max(score, 4)
    elif "ryzen 5" in text:
        score = max(score, 3)

    if "7th" in text or "6th" in text:
        score -= 1
    if "10th" in text or "11th" in text or "12th" in text:
        score += 1

    return max(score, 1)

df["Cpu_Score"] = df["Cpu"].apply(extract_cpu)

def gpu_tier(x):
    x = str(x).lower()

    if "rtx" in x:
        return 6
    elif "gtx 16" in x:
        return 5
    elif "gtx 10" in x:
        return 4
    elif "mx" in x:
        return 3
    elif "intel" in x:
        return 1
    return 2

df["Gpu_Score"] = df["Gpu"].apply(gpu_tier)

def extract_storage(text):
    text = str(text)
    ssd = re.search(r'(\d+)GB SSD', text)
    hdd = re.search(r'(\d+)GB HDD', text)

    ssd = int(ssd.group(1)) if ssd else 0
    hdd = int(hdd.group(1)) if hdd else 0

    return ssd, hdd

df["SSD"], df["HDD"] = zip(*df["Memory"].apply(extract_storage))
df["Storage_GB"] = df["SSD"] + df["HDD"]

df["Touchscreen"] = df["ScreenResolution"].astype(str).str.contains("Touchscreen").astype(int)
df["IPS"] = df["ScreenResolution"].astype(str).str.contains("IPS").astype(int)

def resolution_score(text):
    text = str(text).lower()
    if "4k" in text or "3840" in text:
        return 3
    elif "1920" in text:
        return 2
    return 1

df["Resolution_Score"] = df["ScreenResolution"].apply(resolution_score)

df["Performance_Index"] = (
    df["Cpu_Score"] * 2 +
    df["Gpu_Score"] * 3 +
    df["Ram"]
)

df["Log_Ram"] = np.log1p(df["Ram"])
df["Log_Storage"] = np.log1p(df["Storage_GB"])

df["Ram_Cpu"] = df["Ram"] * df["Cpu_Score"]
df["Ram_GPU"] = df["Ram"] * df["Gpu_Score"]
df["Cpu_GPU"] = df["Cpu_Score"] * df["Gpu_Score"]
df["SSD_Ram"] = df["SSD"] * df["Ram"]

# =========================
# 4. FEATURES
# =========================
features = [
    "Company",
    "TypeName",
    "Ram",
    "Cpu_Score",
    "Gpu_Score",
    "OpSys",
    "Inches",
    "Weight",
    "SSD",
    "HDD",
    "Storage_GB",
    "IPS",
    "Touchscreen",
    "Resolution_Score",
    "Ram_Cpu",
    "Ram_GPU",
    "Cpu_GPU",
    "SSD_Ram",
    "Performance_Index",
    "Log_Ram",
    "Log_Storage"
]

df["Performance_Index"] = (
    df["Cpu_Score"] * 2 +
    df["Gpu_Score"] * 3 +
    df["Ram"]
)

X = df[features]
y = np.log1p(df["Price_PHP"])

# fill missing values
for col in X.select_dtypes(include=[np.number]).columns:
    X[col] = X[col].fillna(X[col].median())

for col in X.select_dtypes(include=["object"]).columns:
    X[col] = X[col].fillna("Unknown")

X = pd.get_dummies(X)

# =========================
# 5. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# =========================
# 6. MODELS
# =========================
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=4000,
        learning_rate=0.02,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1,
        min_child_weight=1,
        random_state=42,
        n_jobs=-1
    )
}

results = []

# =========================
# 7. TRAIN + EVALUATE
# =========================
for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae_log = mean_absolute_error(y_test, y_pred)

    y_pred_real = np.expm1(y_pred)
    y_test_real = np.expm1(y_test)

    mae_real = mean_absolute_error(y_test_real, y_pred_real)

    results.append({
        "Model": name,
        "R2 Score": r2,
        "MAE (log)": mae_log,
        "MAE (PHP)": mae_real
    })

    print("\n========================")
    print(f"{name}")
    print("========================")
    print("R2:", r2)
    print("MAE (log):", mae_log)
    print("MAE (PHP):", mae_real)

    # =========================
# SAVE METRICS DICTIONARY
# =========================
metrics_dict = {}

for r in results:
    metrics_dict[r["Model"]] = {
        "r2": r["R2 Score"],
        "mae_php": r["MAE (PHP)"],
        "mae_log": r["MAE (log)"]
    }

joblib.dump(metrics_dict, os.path.join(base_dir, "metrics.pkl"))

# =========================
# 8. SUMMARY TABLE
# =========================
results_df = pd.DataFrame(results)
metrics_dict = {}

for r in results:
    metrics_dict[r["Model"]] = {
        "r2": r["R2 Score"],
        "mae_php": r["MAE (PHP)"]
    }

joblib.dump(metrics_dict, os.path.join(base_dir, "metrics.pkl"))
print("\n========================")
print("FINAL COMPARISON")
print("========================")
print(results_df.sort_values(by="R2 Score", ascending=False))

# =========================
# 9. SAVE BEST MODEL (XGBOOST)
# =========================
best_model = models["XGBoost"]

joblib.dump(best_model, os.path.join(base_dir, "model.pkl"))
joblib.dump(X.columns, os.path.join(base_dir, "columns.pkl"))

print("\n✅ DONE - ALL MODELS TRAINED + COMPARED")