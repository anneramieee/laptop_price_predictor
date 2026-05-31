from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import re
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("dataset/laptop_price.csv", encoding="latin1")

# =========================
# FEATURE ENGINEERING (MUST MATCH TRAINING)
# =========================

EUR_TO_PHP = 60
df["Price_PHP"] = df["Price_euros"] * EUR_TO_PHP

# RAM numeric
df["Ram"] = df["Ram"].astype(str).str.replace("GB", "", regex=False)
df["Ram"] = pd.to_numeric(df["Ram"], errors="coerce")

# Weight numeric
df["Weight"] = df["Weight"].astype(str).str.replace("kg", "", regex=False)
df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce")

# CPU speed extraction
def extract_cpu_speed(text):
    match = re.search(r'(\d+(\.\d+)?)GHz', str(text))
    if match:
        return float(match.group(1))
    return 2.5

df["Cpu_Speed"] = df["Cpu"].apply(extract_cpu_speed)




def gpu_score(text):
    text = str(text).lower()

    if "rtx" in text:
        return 6
    elif "gtx 16" in text:
        return 5
    elif "gtx 10" in text:
        return 4
    elif "mx" in text:
        return 3
    elif "intel" in text:
        return 1
    return 2


def extract_storage_auto(text):
    text = str(text)
    ssd = re.search(r'(\d+)GB SSD', text)
    hdd = re.search(r'(\d+)GB HDD', text)

    ssd = int(ssd.group(1)) if ssd else 0
    hdd = int(hdd.group(1)) if hdd else 0
    return ssd + hdd


def cpu_score(text):
    text = str(text).lower()

    if "i9" in text:
        return 6
    elif "i7" in text:
        return 5
    elif "i5" in text:
        return 4
    elif "i3" in text:
        return 3
    elif "ryzen 7" in text:
        return 5
    elif "ryzen 5" in text:
        return 4
    elif "ryzen 3" in text:
        return 3
    else:
        return 2

# CREATE COLUMNS (THIS IS WHAT YOU WERE MISSING)
df["Cpu_Score"] = df["Cpu"].apply(cpu_score)
df["Gpu_Score"] = df["Gpu"].apply(gpu_score)
df["Storage_GB"] = df["Memory"].apply(extract_storage_auto)

recommendation_features = df[
    ["Ram", "Inches", "Weight", "Cpu_Score", "Gpu_Score", "Storage_GB"]
].fillna(0)

knn_model = NearestNeighbors(n_neighbors=6, metric='euclidean')
knn_model.fit(recommendation_features)

# =========================
# BUILD MISSING FEATURES FOR KNN
# =========================




def gpu_score(text):
    text = str(text).lower()

    if "rtx" in text:
        return 6
    elif "gtx 16" in text:
        return 5
    elif "gtx 10" in text:
        return 4
    elif "mx" in text:
        return 3
    elif "intel" in text:
        return 1
    return 2


# CREATE REQUIRED COLUMNS FOR KNN
df["Cpu_Score"] = df["Cpu"].apply(cpu_score)
df["Gpu_Score"] = df["Gpu"].apply(gpu_score)

def extract_storage_auto(text):
    text = str(text)
    ssd = re.search(r'(\d+)GB SSD', text)
    hdd = re.search(r'(\d+)GB HDD', text)

    ssd = int(ssd.group(1)) if ssd else 0
    hdd = int(hdd.group(1)) if hdd else 0
    return ssd + hdd


df["Storage_GB"] = df["Memory"].apply(extract_storage_auto)




# =========================
# LOAD MODEL
# =========================
base_dir = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(base_dir, "model.pkl"))
columns = joblib.load(os.path.join(base_dir, "columns.pkl"))
metrics = joblib.load(os.path.join(base_dir, "metrics.pkl"))



# =========================
# DROPDOWNS
# =========================
companies = sorted(df["Company"].dropna().unique())
types = sorted(df["TypeName"].dropna().unique())
rams = sorted(df["Ram"].dropna().unique())
cpus = sorted(df["Cpu"].dropna().unique())
gpus = sorted(df["Gpu"].dropna().unique())
oses = sorted(df["OpSys"].dropna().unique())
inches = sorted(df["Inches"].dropna().unique())
weights = sorted(df["Weight"].dropna().unique())
memories = sorted(df["Memory"].dropna().unique())
screens = sorted(df["ScreenResolution"].dropna().unique())

dropdown_data = df[[
    "Company",
    "TypeName",
    "Ram",
    "Cpu",
    "Gpu",
    "OpSys",
    "Inches",
    "Weight",
    "Memory",
    "ScreenResolution"
]].drop_duplicates().to_dict(orient="records")


# =========================
# CPU FUNCTION FOR INPUT
# =========================
def extract_cpu_speed(cpu_text):
    match = re.search(r'(\d+(\.\d+)?)GHz', str(cpu_text))
    if match:
        return float(match.group(1))
    return 2.5

# =========================
# ROUTES
# =========================
@app.route('/')
def home():
    return render_template("indexx.html",
        companies=companies,
        types=types,
        rams=rams,
        cpus=cpus,
        gpus=gpus,
        oses=oses,
        inches=inches,
        weights=weights,
        memories=memories,
        screens=screens
    )

@app.route('/predictor')
def predictor():
    return render_template("index.html",
        companies=companies,
        types=types,
        rams=rams,
        cpus=cpus,
        gpus=gpus,
        oses=oses,
        inches=inches,
        weights=weights,
        memories=memories,
        screens=screens,
        dropdown_data=dropdown_data
    )

def extract_storage(text):
    text = str(text)
    ssd = re.search(r'(\d+)GB SSD', text)
    hdd = re.search(r'(\d+)GB HDD', text)

    ssd = int(ssd.group(1)) if ssd else 0
    hdd = int(hdd.group(1)) if hdd else 0

    return ssd, hdd

# =========================
# PREDICT
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    company = request.form["company"]
    type_ = request.form["type"]

    ram = int(request.form["ram"].replace("GB", ""))

    cpu_raw = request.form["cpu"]

    gpu = request.form["gpu"].split()[0]
    os_ = request.form["os"]

    inches_selected = float(request.form["inches"])
    weight_selected = float(request.form["weight"])
    memory_selected = request.form["memory"]
    screen_selected = request.form["screen"]

    ssd, hdd = extract_storage(memory_selected)
    storage = ssd + hdd


# =========================
# BUILD FEATURES EXACTLY LIKE TRAINING
# =========================




    def gpu_score(text):
        text = str(text).lower()

        if "rtx" in text:
            return 6
        elif "gtx 16" in text:
            return 5
        elif "gtx 10" in text:
            return 4
        elif "mx" in text:
            return 3
        elif "intel" in text:
            return 1
        return 2


    cpu_s = cpu_score(cpu_raw)
    gpu_s = gpu_score(gpu)

    touchscreen = 1 if "touch" in screen_selected.lower() else 0
    ips = 1 if "ips" in screen_selected.lower() else 0

    def resolution_score(text):
        text = str(text).lower()
        if "4k" in text or "3840" in text:
            return 3
        elif "1920" in text:
            return 2
        return 1

    res_score = resolution_score(screen_selected)



    touchscreen = 1 if "touch" in screen_selected.lower() else 0
    ips = 1 if "ips" in screen_selected.lower() else 0


    input_data = pd.DataFrame([{
        "Company": company,
        "TypeName": type_,
        "Ram": ram,
        "Cpu_Score": cpu_s,
        "Gpu_Score": gpu_s,
        "OpSys": os_,
        "Inches": inches_selected,
        "Weight": weight_selected,
        "SSD": ssd,
        "HDD": hdd,
        "Storage_GB": storage,
        "IPS": ips,
        "Touchscreen": touchscreen,
        "Resolution_Score": res_score,

        "Ram_Cpu": ram * cpu_s,
        "Ram_GPU": ram * gpu_s,
        "Cpu_GPU": cpu_s * gpu_s,
        "SSD_Ram": ssd * ram,

        "Performance_Index": cpu_s * 2 + gpu_s * 3 + ram,
        "Log_Ram": np.log1p(ram),
        "Log_Storage": np.log1p(storage)
    }])

    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(columns=columns, fill_value=0)
    pred_php = np.expm1(model.predict(input_data)[0])


    pred_log = model.predict(input_data)[0]
    pred_php = np.expm1(pred_log)

    # clamp unrealistic values
    pred_php = max(min(pred_php, df["Price_PHP"].max()), df["Price_PHP"].min())

    pred_eur = pred_php / EUR_TO_PHP

    # =========================
    # EXACT MATCH RECOMMENDATIONS
    # =========================

    recommendations_df = df[
        (df["Company"] == company) &
        (df["TypeName"] == type_) &
        (df["Ram"] == ram) &
        (df["Cpu"] == cpu_raw) &
        (df["Gpu"].str.contains(gpu, case=False, na=False)) &
        (df["OpSys"] == os_) &
        (df["Inches"] == inches_selected) &
        (df["Weight"] == weight_selected) &
        (df["Memory"] == memory_selected) &
        (df["ScreenResolution"] == screen_selected)
    ].copy()

    recommendations = recommendations_df.head(5).to_dict(orient="records")

    return render_template("index.html",
        prediction_php=round(pred_php, 2),
        prediction_eur=round(pred_eur, 2),
        companies=companies,
        types=types,
        rams=rams,
        cpus=cpus,
        gpus=gpus,
        oses=oses,
        inches=inches,
        weights=weights,
        memories=memories,
        screens=screens,
        dropdown_data=dropdown_data,
        recommendations=recommendations
    )

# =========================
# EDA
# =========================
@app.route('/eda')
def eda():

    # =========================
    # PREP DATA
    # =========================
    X = df.copy()
    X = pd.get_dummies(X)
    y = np.log1p(df["Price_PHP"])

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # =========================
    # 1. PRICE DISTRIBUTION
    # =========================
    plt.figure(figsize=(12,6))
    sns.histplot(df["Price_PHP"], bins=30, kde=True)
    plt.title("Laptop Price Distribution")

    img1 = io.BytesIO()
    plt.savefig(img1, format="png")
    img1.seek(0)
    graph1 = base64.b64encode(img1.getvalue()).decode()
    plt.close()

    # =========================
    # 2. COMPANY DISTRIBUTION
    # =========================
    plt.figure(figsize=(12,6))
    df["Company"].value_counts().plot(kind="bar")
    plt.title("Laptop Count per Company")
    plt.xticks(rotation=45)

    img2 = io.BytesIO()
    plt.savefig(img2, format="png")
    img2.seek(0)
    graph2 = base64.b64encode(img2.getvalue()).decode()
    plt.close()

    # =========================
    # 3. RAM vs PRICE
    # =========================
    plt.figure(figsize=(10,6))
    sns.boxplot(x="Ram", y="Price_PHP", data=df)
    plt.title("RAM vs Price")

    img3 = io.BytesIO()
    plt.savefig(img3, format="png")
    img3.seek(0)
    graph3 = base64.b64encode(img3.getvalue()).decode()
    plt.close()

    # =========================
    # 4. COMPANY AVG PRICE
    # =========================
    plt.figure(figsize=(12,6))
    df.groupby("Company")["Price_PHP"].mean().sort_values().plot(kind="bar")
    plt.title("Average Price by Company")

    img4 = io.BytesIO()
    plt.savefig(img4, format="png")
    img4.seek(0)
    graph4 = base64.b64encode(img4.getvalue()).decode()
    plt.close()

    # =========================
    # 5. TYPE AVG PRICE
    # =========================
    plt.figure(figsize=(12,6))
    df.groupby("TypeName")["Price_PHP"].mean().sort_values().plot(kind="bar")
    plt.title("Average Price by Laptop Type")

    img5 = io.BytesIO()
    plt.savefig(img5, format="png")
    img5.seek(0)
    graph5 = base64.b64encode(img5.getvalue()).decode()
    plt.close()

    # =========================
    # 6. CORRELATION HEATMAP
    # =========================
    plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", annot=False)
    plt.title("Correlation Heatmap")

    img6 = io.BytesIO()
    plt.savefig(img6, format="png")
    img6.seek(0)
    graph6 = base64.b64encode(img6.getvalue()).decode()
    plt.close()

    # =========================
    # MODEL RESULTS (NO RETRAINING)
    # =========================
    results = [
        {
            "Model": "Linear Regression",
            "R2 Score": metrics["Linear Regression"]["r2"],
            "MAE (PHP)": metrics["Linear Regression"]["mae_php"]
        },
        {
            "Model": "Random Forest",
            "R2 Score": metrics["Random Forest"]["r2"],
            "MAE (PHP)": metrics["Random Forest"]["mae_php"]
        },
        {
            "Model": "XGBoost",
            "R2 Score": metrics["XGBoost"]["r2"],
            "MAE (PHP)": metrics["XGBoost"]["mae_php"]
        }
    ]

    return render_template("eda.html",
        graph1=graph1,
        graph2=graph2,
        graph3=graph3,
        graph4=graph4,
        graph5=graph5,
        graph6=graph6,
        results=results
    )
# =========================
# LAPTOP TABLE
# =========================
@app.route('/laptops')
def laptops():

    company = request.args.get("company")

    filtered_df = df.copy()

    # FILTER BY COMPANY (IF SELECTED)
    if company and company != "All":
        filtered_df = filtered_df[filtered_df["Company"] == company]

    table_data = filtered_df[[
        "Company",
        "TypeName",
        "Ram",
        "Cpu",
        "Gpu",
        "OpSys",
        "Price_euros",
        "Price_PHP"
    ]].to_dict(orient="records")

    companies = sorted(df["Company"].dropna().unique())

    return render_template(
        "laptops.html",
        laptops=table_data,
        companies=companies,
        selected_company=company
    )

if __name__ == "__main__":
    app.run(debug=True)
