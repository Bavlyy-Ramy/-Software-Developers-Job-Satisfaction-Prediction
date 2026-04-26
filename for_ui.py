"""
DevPredict — Job Satisfaction Predictor
Flask app replicating solution.py's full ML pipeline with all models.
"""

import os, json, warnings, joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, VotingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join(os.path.dirname(__file__), "train_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

TOP_FEATURES = [
    "Age", "EdLevel", "WorkExp", "YearsCode", "DevType",
    "RemoteWork", "OrgSize", "Industry", "ICorPM", "AIThreat",
]

FEATURE_OPTIONS = {
    "Age": [
        "18-24 years old", "25-34 years old", "35-44 years old",
        "45-54 years old", "55-64 years old", "65 years or older",
        "Under 18 years old",
    ],
    "EdLevel": [
        "Primary/elementary school",
        "Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)",
        "Some college/university study without earning a degree",
        "Associate degree (A.A., A.S., etc.)",
        "Bachelor's degree (B.A., B.S., B.Eng., etc.)",
        "Master's degree (M.A., M.S., M.Eng., MBA, etc.)",
        "Professional degree (JD, MD, Ph.D, Ed.D, etc.)",
        "Something else",
    ],
    "DevType": [
        "Developer, full-stack", "Developer, back-end", "Developer, front-end",
        "Developer, mobile", "Developer, desktop or enterprise applications",
        "Developer, embedded applications or devices", "Developer, game or graphics",
        "Developer, QA or test", "Developer, AI apps or physical AI",
        "Data scientist", "Data engineer", "Data or business analyst",
        "AI/ML engineer", "DevOps engineer or professional",
        "Cloud infrastructure engineer", "System administrator",
        "Database administrator or engineer", "Cybersecurity or InfoSec professional",
        "Engineering manager", "Product manager", "Project manager",
        "Architect, software or solutions", "Academic researcher",
        "Applied scientist", "Senior executive (C-suite, VP, etc.)",
        "Support engineer or analyst", "UX, Research Ops or UI design professional",
        "Financial analyst or engineer", "Founder, technology or otherwise",
        "Student", "Retired",
    ],
    "RemoteWork": [
        "Remote",
        "Hybrid (some in-person, leans heavy to flexibility)",
        "Hybrid (some remote, leans heavy to in-person)",
        "In-person",
        "Your choice (very flexible, you can come in when you want or just as needed)",
    ],
    "OrgSize": [
        "Just me - I am a freelancer, sole proprietor, etc.",
        "Less than 20 employees", "20 to 99 employees",
        "100 to 499 employees", "500 to 999 employees",
        "1,000 to 4,999 employees", "5,000 to 9,999 employees",
        "10,000 or more employees", "I don't know",
    ],
    "Industry": [
        "Software Development", "Computer Systems Design and Services",
        "Internet, Telecomm or Information Services",
        "Banking/Financial Services", "Fintech", "Insurance",
        "Healthcare", "Higher Education", "Government",
        "Manufacturing", "Energy", "Retail and Consumer Services",
        "Media & Advertising Services", "Transportation, or Supply Chain",
        "Other",
    ],
    "ICorPM": ["Individual contributor", "People manager"],
    "AIThreat": ["Yes", "No", "I'm not sure"],
}

# ---------- Columns to drop (same as solution.py) ----------
ID_COLS = ["ResponseId"]
FREE_TEXT_COLS = [
    "TechEndorse_13_TEXT", "TechOppose_15_TEXT",
    "LanguagesHaveEntry", "LanguagesWantEntry",
    "DatabaseHaveEntry", "DatabaseWantEntry",
    "PlatformHaveEntry", "PlatformWantEntry",
    "WebframeHaveEntry", "WebframeWantEntry",
    "DevEnvHaveEntry", "DevEnvWantEntry",
    "SOTagsHaveEntry", "CommPlatformHaveEntr", "CommPlatformWantEntr",
    "SOTagsWant Entry", "OfficeStackHaveEntry", "OfficeStackWantEntry",
    "AIModelsHaveEntry", "AIModelsWantEntry",
    "SO_Actions_15_TEXT", "AIAgentKnowWrite", "AIAgentOrchWrite",
    "AIAgentObsWrite", "AIAgentExtWrite", "AIOpen", "AIExplain",
    "AIAgentOrchestration",
]
REDUNDANT_CHOICE_COLS = [
    "LearnCodeChoose", "LanguageChoice", "DatabaseChoice",
    "PlatformChoice", "WebframeChoice", "DevEnvsChoice", "AIModelsChoice",
]
FUTURE_INTENT_COLS = [
    "LanguageWantToWorkWith", "DatabaseWantToWorkWith",
    "PlatformWantToWorkWith", "WebframeWantToWorkWith",
    "DevEnvsWantToWorkWith", "SOTagsWantToWorkWith",
    "OfficeStackAsyncWantToWorkWith", "CommPlatformWantToWorkWith",
    "AIModelsWantToWorkWith", "LanguageAdmired", "DatabaseAdmired",
    "PlatformAdmired", "WebframeAdmired", "DevEnvsAdmired",
    "SOTagsAdmired", "OfficeStackAsyncAdmired", "CommPlatformAdmired",
    "AIModelsAdmired",
]
COMP_REDUNDANT_COLS = ["CompTotal", "Currency"]
SURVEY_ROUTING_COLS = ["TechEndorseIntro"]
SO_RANKING_COLS = [
    "SO_Actions_1", "SO_Actions_16", "SO_Actions_3", "SO_Actions_4",
    "SO_Actions_5", "SO_Actions_6", "SO_Actions_9", "SO_Actions_7",
    "SO_Actions_10", "SO_Actions_15", "SOVisitFreq", "SODuration",
    "SOFriction", "SOPartFreq", "SOComm", "SO_Dev_Content", "SOAccount",
    "SOTagsHaveWorkedWith",
]
TECH_RANKING_COLS = [
    "TechEndorse_1", "TechEndorse_2", "TechEndorse_3", "TechEndorse_4",
    "TechEndorse_5", "TechEndorse_6", "TechEndorse_7", "TechEndorse_8",
    "TechEndorse_9", "TechEndorse_13",
    "TechOppose_1", "TechOppose_2", "TechOppose_3", "TechOppose_5",
    "TechOppose_7", "TechOppose_9", "TechOppose_11", "TechOppose_13",
    "TechOppose_16", "TechOppose_15",
]
PERSONAL_COLS = ["ToolCountPersonal", "OpSysPersonal use"]

ALL_DROP_COLS = (
    ID_COLS + FREE_TEXT_COLS + REDUNDANT_CHOICE_COLS + FUTURE_INTENT_COLS
    + COMP_REDUNDANT_COLS + SURVEY_ROUTING_COLS
    + SO_RANKING_COLS + TECH_RANKING_COLS + PERSONAL_COLS
)

MODEL_NAMES = [
    "Linear Regression",
    "Random Forest",
    "Gradient Boosting",
    "Hist Gradient Boosting",
    "Voting Regressor",
    "SVC",
    "PCA + Linear Regression",
    "PCA + Random Forest",
    "PCA + Gradient Boosting",
    "SVC + PCA",
]


# ===================================================================
# TRAINING
# ===================================================================

def train_pipeline():
    print("[*] Loading data ...")
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=["JobSat"])
    print(f"  Rows after dropping missing JobSat: {len(data)}")

    # --- Drop columns ---
    cols_to_drop = [c for c in ALL_DROP_COLS if c in data.columns]
    data = data.drop(columns=cols_to_drop)

    threshold_missing = 0.6 * len(data)
    high_miss = data.columns[data.isnull().sum() > threshold_missing]
    data = data.drop(columns=high_miss)
    data = data.drop_duplicates()
    print(f"  Shape after cleanup: {data.shape}")

    # --- Separate target ---
    y = data["JobSat"]
    data = data.drop(columns=["JobSat"])

    # --- Save defaults for non-user columns ---
    numerical_cols = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = data.select_dtypes(include=["object"]).columns.tolist()
    raw_columns = data.columns.tolist()

    defaults = {}
    for col in data.columns:
        if col in numerical_cols:
            defaults[col] = float(data[col].median()) if data[col].notna().any() else 0.0
        else:
            mode = data[col].mode()
            defaults[col] = str(mode.iloc[0]) if len(mode) > 0 else "Unknown"

    # --- Impute numerical ---
    data[numerical_cols] = data[numerical_cols].replace([np.inf, -np.inf], np.nan)
    data[numerical_cols] = data[numerical_cols].clip(lower=-1e12, upper=1e12)
    rf_imputer = IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=10, max_depth=10, n_jobs=-1, random_state=42
        ),
        max_iter=5, random_state=42,
    )
    data[numerical_cols] = rf_imputer.fit_transform(data[numerical_cols].astype(np.float64))

    # --- Impute categorical ---
    data[categorical_cols] = data[categorical_cols].fillna("Unknown")

    # --- Outlier capping ---
    high_card_num = [c for c in numerical_cols if data[c].nunique() > 20]
    outlier_bounds = {}
    for col in high_card_num:
        Q1, Q3 = data[col].quantile(0.25), data[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        data[col] = data[col].clip(lo, hi)
        outlier_bounds[col] = (float(lo), float(hi))

    # --- Log transform ---
    log_cols = []
    for col in high_card_num:
        if abs(data[col].skew()) > 1:
            data[col] = np.log1p(data[col])
            log_cols.append(col)

    # --- Binary encoding ---
    binary_map = {"Yes": 1, "No": 0, "True": 1, "False": 0}
    binary_cols = []
    for col in categorical_cols:
        if col not in data.columns:
            continue
        uv = set(data[col].dropna().unique())
        if uv.issubset(set(binary_map.keys())):
            data[col] = data[col].map(binary_map)
            binary_cols.append(col)

    # --- MLB encoding ---
    mlb_info = {}
    multi_cols = [
        c for c in data.select_dtypes(include="object").columns
        if data[c].str.contains(";", na=False).any()
    ]
    for col in multi_cols:
        data[col] = data[col].fillna("").apply(lambda x: x.split(";") if x else [])
        all_vals = pd.Series([v for lst in data[col] for v in lst])
        top_vals = set(all_vals.value_counts().head(15).index)
        data[col] = data[col].apply(lambda x: [v for v in x if v in top_vals])
        mlb = MultiLabelBinarizer()
        encoded = mlb.fit_transform(data[col])
        dummies = pd.DataFrame(
            encoded,
            columns=[f"{col}_{v}" for v in mlb.classes_],
            index=data.index,
        ).astype(int)
        data = pd.concat([data.drop(columns=[col]), dummies], axis=1)
        mlb_info[col] = mlb

    # --- One-hot (low card) + Frequency (high card) ---
    remaining_cat = data.select_dtypes(include="object").columns.tolist()
    low_card = [c for c in remaining_cat if data[c].nunique() <= 15]
    high_card = [c for c in remaining_cat if data[c].nunique() > 15]

    # Save categories before one-hot
    onehot_categories = {}
    for col in low_card:
        cats = sorted(data[col].dropna().unique().tolist())
        onehot_categories[col] = cats

    data = pd.get_dummies(data, columns=low_card, drop_first=True, dtype=int)

    freq_maps = {}
    for col in high_card:
        freq = data[col].value_counts(normalize=True)
        freq_maps[col] = freq.to_dict()
        data[col] = data[col].map(freq)

    # --- Feature selection ---
    X = data.copy()
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop_corr = [c for c in upper.columns if any(upper[c] > 0.9)]
    X = X.drop(columns=to_drop_corr)

    selector = VarianceThreshold(threshold=0.01)
    X = pd.DataFrame(
        selector.fit_transform(X),
        columns=X.columns[selector.get_support()],
        index=X.index,
    )

    corr_target = X.corrwith(y).abs().sort_values(ascending=False)
    selected = corr_target[corr_target > 0.01].index
    X = X[selected]

    rf_fs = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_fs.fit(X, y)
    importances = pd.Series(rf_fs.feature_importances_, index=X.columns).sort_values(ascending=False)
    X = X[importances.head(100).index]
    X = X.clip(-1e6, 1e6).astype(np.float64)

    final_features = X.columns.tolist()
    print(f"  Final features: {len(final_features)}")

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Train all models ---
    lr = LinearRegression()
    rf = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5,
                               min_samples_leaf=2, random_state=42, n_jobs=-1)
    gbr = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    hgb = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=5, random_state=42)
    vr = VotingRegressor(estimators=[('lr', LinearRegression()), ('rf', RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('gbr', GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)),
        ('hgb', HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=5, random_state=42))])
    svc = SVC(kernel='rbf', decision_function_shape='ovr')

    metrics = {}
    trained_models = {}

    for name, model in [("Linear Regression", lr), ("Random Forest", rf),
                        ("Gradient Boosting", gbr), ("Hist Gradient Boosting", hgb),
                        ("Voting Regressor", vr)]:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        metrics[name] = {"MSE": round(mse, 4), "RMSE": round(mse ** 0.5, 4), "R2": round(r2, 4), "type": "regression"}
        trained_models[name] = model
        print(f"  {name}: MSE={mse:.4f} R2={r2:.4f}")

    svc.fit(X_train, y_train.astype(int))
    svc_pred = svc.predict(X_test)
    svc_acc = accuracy_score(y_test.astype(int), svc_pred)
    metrics["SVC"] = {"Accuracy": round(svc_acc, 4), "type": "classification"}
    trained_models["SVC"] = svc
    print(f"  SVC: Accuracy={svc_acc:.4f}")

    # --- PCA models ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"  PCA: {X.shape[1]} -> {X_pca.shape[1]} components")

    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_pca, y, test_size=0.2, random_state=42)

    for name, model in [
        ("PCA + Linear Regression", LinearRegression()),
        ("PCA + Random Forest", RandomForestRegressor(n_estimators=200, max_depth=15,
            min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ("PCA + Gradient Boosting", GradientBoostingRegressor(n_estimators=100,
            learning_rate=0.1, max_depth=5, random_state=42)),
    ]:
        model.fit(X_train_p, y_train_p)
        pred = model.predict(X_test_p)
        mse = mean_squared_error(y_test_p, pred)
        r2 = r2_score(y_test_p, pred)
        metrics[name] = {"MSE": round(mse, 4), "RMSE": round(mse ** 0.5, 4), "R2": round(r2, 4), "type": "pca_regression"}
        trained_models[name] = model
        print(f"  {name}: MSE={mse:.4f} R2={r2:.4f}")

    svc_pca_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95, random_state=42)),
        ('svc', SVC(kernel='rbf', C=1.0, gamma='scale')),
    ])
    svc_pca_pipe.fit(X_train, y_train.astype(int))
    svc_pca_pred = svc_pca_pipe.predict(X_test)
    svc_pca_acc = accuracy_score(y_test.astype(int), svc_pca_pred)
    metrics["SVC + PCA"] = {"Accuracy": round(svc_pca_acc, 4), "type": "pca_classification"}
    trained_models["SVC + PCA"] = svc_pca_pipe
    print(f"  SVC + PCA: Accuracy={svc_pca_acc:.4f}")

    # --- Feature importance (from RF) ---
    rf_imp = pd.Series(trained_models["Random Forest"].feature_importances_,
                       index=final_features).sort_values(ascending=False)
    imp_dict = {k: round(v, 4) for k, v in rf_imp.head(15).items()}

    # --- Save everything ---
    artifacts = {
        "defaults": defaults,
        "raw_columns": raw_columns,
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "outlier_bounds": outlier_bounds,
        "log_cols": log_cols,
        "binary_cols": binary_cols,
        "mlb_info": mlb_info,
        "onehot_categories": onehot_categories,
        "freq_maps": freq_maps,
        "final_features": final_features,
    }
    joblib.dump(artifacts, os.path.join(MODEL_DIR, "artifacts.pkl"))
    joblib.dump(trained_models, os.path.join(MODEL_DIR, "models.pkl"))
    joblib.dump(rf_imputer, os.path.join(MODEL_DIR, "rf_imputer.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "pca_scaler.pkl"))
    joblib.dump(pca, os.path.join(MODEL_DIR, "pca.pkl"))

    metrics["_importances"] = imp_dict
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n[SAVED] All models and artifacts saved.")
    return metrics


# ===================================================================
# PREDICTION
# ===================================================================

def predict_single(user_input: dict, model_name: str) -> dict:
    artifacts = joblib.load(os.path.join(MODEL_DIR, "artifacts.pkl"))
    models = joblib.load(os.path.join(MODEL_DIR, "models.pkl"))

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")

    defaults = artifacts["defaults"]
    raw_columns = artifacts["raw_columns"]
    numerical_cols = artifacts["numerical_cols"]
    outlier_bounds = artifacts["outlier_bounds"]
    log_cols = artifacts["log_cols"]
    binary_cols = artifacts["binary_cols"]
    mlb_info = artifacts["mlb_info"]
    onehot_categories = artifacts["onehot_categories"]
    freq_maps = artifacts["freq_maps"]
    final_features = artifacts["final_features"]

    # Build raw row
    row = {}
    for col in raw_columns:
        if col in user_input:
            row[col] = user_input[col]
        else:
            row[col] = defaults.get(col, 0)

    df = pd.DataFrame([row])

    # Numerical: clip + outlier cap + log transform
    for col in numerical_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(defaults.get(col, 0))

    for col, (lo, hi) in outlier_bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    for col in log_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col].astype(float))

    # Binary encoding
    binary_map = {"Yes": 1, "No": 0, "True": 1, "False": 0}
    for col in binary_cols:
        if col in df.columns:
            val = str(df[col].iloc[0])
            df[col] = binary_map.get(val, 0)

    # MLB encoding
    for col, mlb in mlb_info.items():
        if col in df.columns:
            val = str(df[col].iloc[0])
            split_vals = val.split(";") if val and val != "nan" else []
            encoded = mlb.transform([split_vals])
            dummy_cols = [f"{col}_{v}" for v in mlb.classes_]
            dummies = pd.DataFrame(encoded, columns=dummy_cols, index=df.index).astype(int)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)

    # One-hot encoding
    for col, cats in onehot_categories.items():
        if col in df.columns:
            val = df[col].iloc[0]
            df = df.drop(columns=[col])
            for cat in cats[1:]:  # drop_first
                col_name = f"{col}_{cat}"
                df[col_name] = 1 if str(val) == str(cat) else 0

    # Frequency encoding
    for col, fmap in freq_maps.items():
        if col in df.columns:
            val = str(df[col].iloc[0])
            df[col] = fmap.get(val, 0.0)

    # Align to final features
    for feat in final_features:
        if feat not in df.columns:
            df[feat] = 0
    df = df[final_features].apply(pd.to_numeric, errors="coerce").fillna(0)
    df = df.clip(-1e6, 1e6).astype(np.float64)

    model = models[model_name]

    # PCA regression models need PCA transform
    if model_name.startswith("PCA + "):
        pca_scaler = joblib.load(os.path.join(MODEL_DIR, "pca_scaler.pkl"))
        pca_obj = joblib.load(os.path.join(MODEL_DIR, "pca.pkl"))
        row_scaled = pca_scaler.transform(df)
        row_pca = pca_obj.transform(row_scaled)
        pred = model.predict(row_pca)[0]
    elif model_name == "SVC + PCA":
        # Pipeline handles scaler + PCA internally
        pred = model.predict(df)[0]
    else:
        pred = model.predict(df)[0]

    pred_val = round(float(pred), 2)

    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        m = json.load(f)
    model_type = m.get(model_name, {}).get("type", "regression")
    is_classification = "classification" in model_type

    return {
        "JobSat": pred_val,
        "model": model_name,
        "is_classification": is_classification,
    }


# ===================================================================
# FLASK APP
# ===================================================================
app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    return render_template(
        "index.html",
        feature_options=FEATURE_OPTIONS,
        top_features=TOP_FEATURES,
        model_names=MODEL_NAMES,
        metrics=metrics,
    )


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json()
    model_name = data.pop("_model", "Random Forest")
    try:
        result = predict_single(data, model_name)
        metrics_path = os.path.join(MODEL_DIR, "metrics.json")
        metrics = {}
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                metrics = json.load(f)
        return jsonify({"prediction": result, "metrics": metrics})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/train", methods=["POST"])
def train_route():
    try:
        results = train_pipeline()
        return jsonify({"status": "ok", "metrics": results})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    if not os.path.exists(os.path.join(MODEL_DIR, "models.pkl")):
        print("[FIRST RUN] Training all models ...")
        train_pipeline()
    else:
        print("[OK] Models already trained. Starting server ...")
    app.run(debug=True, port=5000)
