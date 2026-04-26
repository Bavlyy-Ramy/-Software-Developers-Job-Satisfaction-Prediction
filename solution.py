

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, \
    VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

"""## Load Data"""

data = pd.read_csv("train_data.csv")

print("Original shape:", data.shape)

"""## Drop Rows with Missing Target

"""

data = data.dropna(subset=["JobSat"])
print("After dropping missing JobSat:", data.shape)

"""##Drop Irrelevant / Redundant Columns"""

#Pure identifiers (no signal)
id_cols = ["ResponseId"]

#These are open-ended answers that would require NLP and add noise.
free_text_cols = [
    "TechEndorse_13_TEXT",
    "TechOppose_15_TEXT",
    "LanguagesHaveEntry",
    "LanguagesWantEntry",
    "DatabaseHaveEntry",
    "DatabaseWantEntry",
    "PlatformHaveEntry",
    "PlatformWantEntry",
    "WebframeHaveEntry",
    "WebframeWantEntry",
    "DevEnvHaveEntry",
    "DevEnvWantEntry",
    "SOTagsHaveEntry",
    "CommPlatformHaveEntr",
    "CommPlatformWantEntr",
    "SOTagsWant Entry",
    "OfficeStackHaveEntry",
    "OfficeStackWantEntry",
    "AIModelsHaveEntry",
    "AIModelsWantEntry",
    "SO_Actions_15_TEXT",
    "AIAgentKnowWrite",
    "AIAgentOrchWrite",
    "AIAgentObsWrite",
    "AIAgentExtWrite",
    "AIOpen",
    "AIExplain",
    "AIAgentOrchestration",
]

#Redundant duplicates
redundant_choice_cols = [
    "LearnCodeChoose",
    "LanguageChoice",
    "DatabaseChoice",
    "PlatformChoice",
    "WebframeChoice",
    "DevEnvsChoice",
    "AIModelsChoice",
]

#"WantToWorkWith" and "Admired" columns
future_intent_cols = [
    "LanguageWantToWorkWith",
    "DatabaseWantToWorkWith",
    "PlatformWantToWorkWith",
    "WebframeWantToWorkWith",
    "DevEnvsWantToWorkWith",
    "SOTagsWantToWorkWith",
    "OfficeStackAsyncWantToWorkWith",
    "CommPlatformWantToWorkWith",
    "AIModelsWantToWorkWith",
    "LanguageAdmired",
    "DatabaseAdmired",
    "PlatformAdmired",
    "WebframeAdmired",
    "DevEnvsAdmired",
    "SOTagsAdmired",
    "OfficeStackAsyncAdmired",
    "CommPlatformAdmired",
    "AIModelsAdmired",
]

#Compensation columns —  ConvertedCompYearly
comp_redundant_cols = ["CompTotal", "Currency"]

#TechEndorseIntro
survey_routing_cols = ["TechEndorseIntro"]

#SO_Actions ranking columns
so_ranking_cols = [
    "SO_Actions_1", "SO_Actions_16", "SO_Actions_3", "SO_Actions_4",
    "SO_Actions_5", "SO_Actions_6", "SO_Actions_9", "SO_Actions_7",
    "SO_Actions_10", "SO_Actions_15", "SOVisitFreq","SODuration","SOFriction","SOPartFreq","SOComm","SO_Dev_Content","SOAccount","SOTagsHaveWorkedWith",
]

#TechEndorse / TechOppose  columns
tech_ranking_cols = [
    "TechEndorse_1", "TechEndorse_2", "TechEndorse_3", "TechEndorse_4",
    "TechEndorse_5", "TechEndorse_6", "TechEndorse_7", "TechEndorse_8",
    "TechEndorse_9", "TechEndorse_13",
    "TechOppose_1", "TechOppose_2", "TechOppose_3", "TechOppose_5",
    "TechOppose_7", "TechOppose_9", "TechOppose_11", "TechOppose_13",
    "TechOppose_16", "TechOppose_15",
]

personal_cols = [
    "ToolCountPersonal",
    "OpSysPersonal use",

]


cols_to_drop_manual = (
    id_cols + free_text_cols + redundant_choice_cols + future_intent_cols
    + comp_redundant_cols + survey_routing_cols
    + so_ranking_cols + tech_ranking_cols + personal_cols
)

cols_to_drop_manual = [c for c in cols_to_drop_manual if c in data.columns]
data = data.drop(columns=cols_to_drop_manual)
print(f"After manual column drop: {data.shape}")
print(data.columns)

"""
## Drop Columns with >60% Missing Values"""

threshold_missing = 0.6 * len(data)
cols_high_missing = data.columns[data.isnull().sum() > threshold_missing]
print(f"Dropping {len(cols_high_missing)} cols with >60% missing: {list(cols_high_missing)}")
data = data.drop(columns=cols_high_missing)
print("After high-missing drop:", data.shape)

missing_pct = (data.isnull().sum() / len(data) * 100).sort_values(ascending=False)
missing_pct = missing_pct[missing_pct > 0].head(30)

if len(missing_pct) > 0:
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ['tomato' if v > 60 else 'steelblue' for v in missing_pct.values]
    bars = ax.barh(missing_pct.index, missing_pct.values, color=colors, edgecolor='white')
    ax.axvline(60, color='darkred', linestyle='--', linewidth=1.3, label='60% drop threshold')
    ax.set_xlabel('Missing Values (%)')
    ax.set_title('Top Columns by Missing Rate', fontweight='bold', fontsize=13)
    ax.legend()
    for bar, v in zip(bars, missing_pct.values):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2,
                f'{v:.1f}%', va='center', fontsize=8)
    plt.tight_layout()
    plt.show()
else:
    print('No missing values found.')


"""##Remove Duplicate Rows"""

dupes = data.duplicated().sum()
print(f"Duplicate rows: {dupes}")
data = data.drop_duplicates()

"""##Separate Target Variable"""

y = data["JobSat"]
data = data.drop(columns=["JobSat"])

#Target Variable Distribution
vc = y.value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Bar chart
axes[0].bar(vc.index.astype(str), vc.values, color='steelblue', edgecolor='white')
axes[0].set_title('JobSat — Class Counts', fontweight='bold')
axes[0].set_xlabel('Job Satisfaction Level')
axes[0].set_ylabel('Count')
for patch, v in zip(axes[0].patches, vc.values):
    axes[0].text(patch.get_x() + patch.get_width() / 2,
                 patch.get_height() + 15,
                 f'{v:,}', ha='center', va='bottom', fontsize=9)

# Pie chart
axes[1].pie(vc.values, labels=vc.index.astype(str), autopct='%1.1f%%',
            startangle=140, colors=list(plt.cm.tab10.colors[:len(vc)]))
axes[1].set_title('JobSat — Class Share', fontweight='bold')

plt.suptitle('Target Variable: Job Satisfaction', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()


"""##Split Column Types"""

numerical_cols  = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = data.select_dtypes(include=["object"]).columns.tolist()

print(f"Numerical cols  : {len(numerical_cols)}")
print(f"Categorical cols: {len(categorical_cols)}")

#Split Column Types
sample_cols = numerical_cols[:12]
ncols = 4
nrows = -(-len(sample_cols) // ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3))
axes = axes.flatten()

for ax, col in zip(axes, sample_cols):
    ax.hist(data[col].dropna(), bins=30, color='cornflowerblue', edgecolor='white', alpha=0.85)
    ax.set_title(col, fontsize=9, fontweight='bold')
    ax.set_ylabel('Count')

for ax in axes[len(sample_cols):]:
    ax.set_visible(False)

plt.suptitle('Numerical Feature Distributions (sample)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()


"""##Impute Numerical Columns (Iterative / RF-based)"""

print("Imputing numerical columns...")

# Replace inf values and clip to safe float range
data[numerical_cols] = data[numerical_cols].replace([np.inf, -np.inf], np.nan)
data[numerical_cols] = data[numerical_cols].clip(lower=-1e12, upper=1e12)

rf_imputer = IterativeImputer(
    estimator=RandomForestRegressor(
        n_estimators=10, max_depth=10, n_jobs=-1, random_state=42
    ),
    max_iter=5,
    random_state=42,
)
data[numerical_cols] = rf_imputer.fit_transform(
    data[numerical_cols].astype(np.float64)
)
print("Numerical imputation done.")

"""##Impute Categorical Columns (fill with "Unknown")"""

data[categorical_cols] = data[categorical_cols].fillna("Unknown")

"""##Outlier Capping (IQR Method)"""

high_card_num_cols = [c for c in numerical_cols if data[c].nunique() > 20]

def cap_outliers(df, col):
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
    return df

for col in high_card_num_cols:
    data = cap_outliers(data, col)

print("Outlier capping done.")

"""##Log-Transform Skewed Numerical Columns"""

for col in high_card_num_cols:
    if abs(data[col].skew()) > 1:
        data[col] = np.log1p(data[col])
        print(f"  Log-transformed: {col}")

"""##Encode Binary Categorical Columns (Yes/No → 1/0)"""

binary_map = {"Yes": 1, "No": 0, "True": 1, "False": 0}

for col in categorical_cols:
    if col not in data.columns:
        continue
    unique_vals = set(data[col].dropna().unique())
    if unique_vals.issubset(set(binary_map.keys())):
        data[col] = data[col].map(binary_map)
        print(f"  Binary encoded: {col}")

"""##Encode Multi-Value Columns (Semicolon-Separated → MLB)"""

def encode_multi_value_columns(df, top_k=15):
    df = df.copy()
    multi_cols = [
        c for c in df.select_dtypes(include="object").columns
        if df[c].str.contains(";", na=False).any()
    ]
    print(f"Multi-value columns to encode: {multi_cols}")

    for col in multi_cols:
        df[col] = df[col].fillna("").apply(
            lambda x: x.split(";") if x else []
        )
        if top_k:
            all_vals = pd.Series([v for lst in df[col] for v in lst])
            top_vals = set(all_vals.value_counts().head(top_k).index)
            df[col] = df[col].apply(lambda x: [v for v in x if v in top_vals])

        mlb = MultiLabelBinarizer()
        encoded = mlb.fit_transform(df[col])
        dummies = pd.DataFrame(
            encoded,
            columns=[f"{col}_{v}" for v in mlb.classes_],
            index=df.index,
        ).astype(int)

        df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
    return df

data = encode_multi_value_columns(data, top_k=15)
print("Multi-value encoding done. Shape:", data.shape)

"""##Encode Remaining Categorical Columns
- **Low cardinality (≤15 unique values):** One-hot encoding  
- **High cardinality (>15 unique values):** Frequency encoding
"""

remaining_cat = data.select_dtypes(include="object").columns.tolist()

low_card  = [c for c in remaining_cat if data[c].nunique() <= 15]
high_card = [c for c in remaining_cat if data[c].nunique() > 15]

# Low cardinality → One-hot encoding
data = pd.get_dummies(data, columns=low_card, drop_first=True, dtype=int)
print(f"One-hot encoded {len(low_card)} low-cardinality columns.")

# High cardinality → Frequency encoding
for col in high_card:
    freq = data[col].value_counts(normalize=True)
    data[col] = data[col].map(freq)
print(f"Frequency encoded {len(high_card)} high-cardinality columns.")

print("\nAll columns encoded. Shape:", data.shape)

"""##Feature Selection

"""

X = data.copy()

# 14a. Remove highly correlated features (correlation > 0.9)
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop_corr = [c for c in upper.columns if any(upper[c] > 0.9)]
X = X.drop(columns=to_drop_corr)
print(f"Dropped {len(to_drop_corr)} highly correlated features.")

# 14b. Remove low-variance features
selector = VarianceThreshold(threshold=0.01)
X = pd.DataFrame(
    selector.fit_transform(X),
    columns=X.columns[selector.get_support()],
    index=X.index,
)
print("After variance threshold:", X.shape)

# 14c. Remove features with low correlation to target
corr_target = X.corrwith(y).abs().sort_values(ascending=False)
selected = corr_target[corr_target > 0.01].index
X = X[selected]
print("After target correlation filter:", X.shape)

# 14d. Model-based selection (Random Forest importances, top 100)
rf_fs = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_fs.fit(X, y)
importances = pd.Series(rf_fs.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features by RF importance:")
print(importances.head(10))

X = X[importances.head(100).index]
print("After model-based selection:", X.shape)

# Final safety clip
X = X.clip(-1e6, 1e6).astype(np.float64)

#Feature Selection Funnel & Top Importances

# Funnel
stages = ['After encoding', 'After corr filter', 'After var filter',
          'After target corr', 'After RF selection']
counts = [data.shape[1],
          data.shape[1] - len(to_drop_corr),
          len(selected),
          len(selected),
          X.shape[1]]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bar_colors = [plt.cm.RdYlGn(v) for v in [0.15, 0.35, 0.55, 0.7, 0.9]]
axes[0].barh(stages[::-1], counts[::-1], color=bar_colors, edgecolor='white')
for i, (s, v) in enumerate(zip(stages[::-1], counts[::-1])):
    axes[0].text(v + 1, i, str(v), va='center', fontsize=10, fontweight='bold')
axes[0].set_xlabel('Number of Features')
axes[0].set_title('Feature Selection Funnel', fontweight='bold')

top20 = importances.head(20)
bar_c = [plt.cm.Blues(v) for v in top20.values / top20.values.max()]
axes[1].barh(top20.index[::-1], top20.values[::-1], color=bar_c[::-1], edgecolor='white')
for i, v in enumerate(top20.values[::-1]):
    axes[1].text(v + 0.0001, i, f'{v:.4f}', va='center', fontsize=8)
axes[1].set_xlabel('RF Feature Importance')
axes[1].set_title('Top 20 Features (RF Importance)', fontweight='bold')

plt.suptitle('Step 14 — Feature Selection', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# Top Features Correlation Heatmap
top10 = importances.head(10).index.tolist()
corr_data = X[top10].copy()
corr_data['JobSat'] = y.values
corr_mat = corr_data.corr()

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr_mat.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
plt.colorbar(im, ax=ax, label='Pearson r')
ax.set_xticks(range(len(corr_mat.columns)))
ax.set_yticks(range(len(corr_mat.columns)))
ax.set_xticklabels(corr_mat.columns, rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(corr_mat.columns, fontsize=8)
for i in range(len(corr_mat)):
    for j in range(len(corr_mat)):
        val = corr_mat.iloc[i, j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7,
                color='white' if abs(val) > 0.5 else 'black')
ax.set_title('Correlation Matrix — Top 10 Features + Target', fontweight='bold')
plt.tight_layout()
plt.show()


"""##Train / Test Split"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

"""#Train & Evaluate Models (without PCA)

"""
model_results = []

def evaluate(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mse  = mean_squared_error(y_te, pred)
    r2   = r2_score(y_te, pred)
    print(f"\n{name}:")
    print(f"  MSE : {mse:.4f}")
    print(f"  RMSE: {mse**0.5:.4f}")
    print(f"  R²  : {r2:.4f}")
    model_results.append({'Model': name, 'MSE': mse, 'RMSE': mse ** 0.5, 'R2': r2})
    return model

# Define individual models
lr_model  = LinearRegression()
rf_model  = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5,
                                   min_samples_leaf=2, random_state=42, n_jobs=-1)
gbr_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,
                                       max_depth=5, random_state=42)
hgb_model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1,
                                           max_depth=5, random_state=42)

# Voting Regressor ensemble
vr_model = VotingRegressor(estimators=[
    ('lr', lr_model), ('rf', rf_model), ('gbr', gbr_model), ('hgb', hgb_model)
])

models_to_evaluate = [
    ("Linear Regression",       lr_model),
    ("Random Forest",           rf_model),
    ("Gradient Boosting",       gbr_model),
    ("Hist Gradient Boosting",  hgb_model),
    ("Voting Regressor (All)",  vr_model),
]

for name, model in models_to_evaluate:
    evaluate(name, model, X_train, X_test, y_train, y_test)

# SVC Classifier (treats JobSat as a discrete class)
X_train_svc, X_test_svc, y_train_svc, y_test_svc = train_test_split(
    X, y, test_size=0.2, random_state=42
)
svc_model = SVC(kernel='rbf', decision_function_shape='ovr')
svc_model.fit(X_train_svc, y_train_svc)

predictions = svc_model.predict(X_test_svc)
print(f"Accuracy: {accuracy_score(y_test_svc, predictions) * 100:.4f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test_svc, predictions))

res_df = pd.DataFrame(model_results)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

best_r2 = res_df['R2'].max()
colors_r2 = ['#2ecc71' if v == best_r2 else '#3498db' for v in res_df['R2']]
bars = axes[0].barh(res_df['Model'], res_df['R2'], color=colors_r2, edgecolor='white')
axes[0].set_xlabel('R² Score')
axes[0].set_title('R² (higher = better)', fontweight='bold')
axes[0].axvline(0, color='black', linewidth=0.7)
for bar, v in zip(bars, res_df['R2']):
    axes[0].text(max(v, 0) + 0.002, bar.get_y() + bar.get_height() / 2,
                 f'{v:.4f}', va='center', fontsize=8)

best_rmse = res_df['RMSE'].min()
colors_rmse = ['#e74c3c' if v == best_rmse else '#e67e22' for v in res_df['RMSE']]
bars2 = axes[1].barh(res_df['Model'], res_df['RMSE'], color=colors_rmse, edgecolor='white')
axes[1].set_xlabel('RMSE')
axes[1].set_title('RMSE (lower = better)', fontweight='bold')
for bar, v in zip(bars2, res_df['RMSE']):
    axes[1].text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                 f'{v:.4f}', va='center', fontsize=8)

bars3 = axes[2].barh(res_df['Model'], res_df['MSE'], color='mediumpurple', edgecolor='white')
axes[2].set_xlabel('MSE')
axes[2].set_title('MSE (lower = better)', fontweight='bold')
for bar, v in zip(bars3, res_df['MSE']):
    axes[2].text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                 f'{v:.4f}', va='center', fontsize=8)

plt.suptitle('Step 16 — Model Evaluation Summary (No PCA)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()



"""##Cross Validation (5-Fold)"""

print("================ CROSS VALIDATION (5-fold) ================")

for name, model in [
    ("Linear Regression", LinearRegression()),
    ("Random Forest",     RandomForestRegressor(n_estimators=200, max_depth=15,
                          min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ("Gradient Boosting", GradientBoostingRegressor(n_estimators=100,
                          learning_rate=0.1, max_depth=5, random_state=42)),
]:
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2", n_jobs=-1)
    print(f"\n{name}:")
    print(f"  CV scores : {cv_scores.round(4)}")
    print(f"  Mean R²   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

"""##PCA Pipeline (Second Modeling Approach)"""

print("================ PCA PIPELINE ================")

pca_results = []

def evaluate_pca(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    mse = mean_squared_error(y_te, pred)
    r2  = r2_score(y_te, pred)

    pca_results.append({
        'Model': name,
        'MSE': mse,
        'RMSE': mse**0.5,
        'R2': r2
    })

scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca   = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"Original: {X.shape}  →  PCA: {X_pca.shape}")

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

# PCA + Regression models
for name, model in [
    ("Linear Regression", LinearRegression()),
    ("Random Forest", RandomForestRegressor(
        n_estimators=200, max_depth=15,
        min_samples_split=5, min_samples_leaf=2,
        random_state=42, n_jobs=-1)),
    ("Gradient Boosting", GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1,
        max_depth=5, random_state=42)),
]:
    evaluate_pca(f"PCA + {name}", model, X_train_p, X_test_p, y_train_p, y_test_p)

# SVC + PCA Pipeline (Classification)
print("\n================ SVC + PCA RESULT ================")

svc_pca_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca',    PCA(n_components=0.95, random_state=42)),
    ('svc',    SVC(kernel='rbf', C=1.0, gamma='scale')),
])

svc_pca_pipeline.fit(X_train, y_train.astype(int))
y_pred_svc = svc_pca_pipeline.predict(X_test)

print(f"PCA Components kept : {svc_pca_pipeline.named_steps['pca'].n_components_}")
print(f"Accuracy Score      : {accuracy_score(y_test.astype(int), y_pred_svc):.4f}")
print("\nClassification Report:")
print(classification_report(y_test.astype(int), y_pred_svc))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test.astype(int), y_pred_svc))


common = ['Linear Regression', 'Random Forest', 'Gradient Boosting']

no_pca_df = pd.DataFrame(model_results)
pca_df    = pd.DataFrame(pca_results)

r2_no_pca = []
r2_pca = []
rmse_no_pca = []
rmse_pca = []

for m in common:
    r2_no_pca.append(no_pca_df.loc[no_pca_df['Model'] == m, 'R2'].values[0])
    r2_pca.append(pca_df.loc[pca_df['Model'] == f'PCA + {m}', 'R2'].values[0])

    rmse_no_pca.append(no_pca_df.loc[no_pca_df['Model'] == m, 'RMSE'].values[0])
    rmse_pca.append(pca_df.loc[pca_df['Model'] == f'PCA + {m}', 'RMSE'].values[0])

x = np.arange(len(common))
w = 0.35

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# R2 plot
axes[0].bar(x - w/2, r2_no_pca, width=w, label='No PCA', edgecolor='black')
axes[0].bar(x + w/2, r2_pca,    width=w, label='With PCA', edgecolor='black')

axes[0].set_xticks(x)
axes[0].set_xticklabels(common)
axes[0].set_ylabel('R² Score')
axes[0].set_title('R² — PCA vs No PCA')
axes[0].legend()

for i in range(len(x)):
    axes[0].text(x[i] - w/2, r2_no_pca[i], f'{r2_no_pca[i]:.3f}', ha='center')
    axes[0].text(x[i] + w/2, r2_pca[i],    f'{r2_pca[i]:.3f}', ha='center')

# RMSE plot
axes[1].bar(x - w/2, rmse_no_pca, width=w, label='No PCA', edgecolor='black')
axes[1].bar(x + w/2, rmse_pca,    width=w, label='With PCA', edgecolor='black')

axes[1].set_xticks(x)
axes[1].set_xticklabels(common)
axes[1].set_ylabel('RMSE')
axes[1].set_title('RMSE — PCA vs No PCA')
axes[1].legend()

for i in range(len(x)):
    axes[1].text(x[i] - w/2, rmse_no_pca[i], f'{rmse_no_pca[i]:.3f}', ha='center')
    axes[1].text(x[i] + w/2, rmse_pca[i],    f'{rmse_pca[i]:.3f}', ha='center')

plt.tight_layout()
plt.show()