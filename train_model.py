"""
train_model.py
Run this ONCE before starting the Flask app.
Trains a Random Forest classifier to predict accident severity (High/Low)
and saves the model + encoders to /models/
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os, json

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("data/global_traffic_accidents.csv")

# ── Feature engineering ────────────────────────────────────────────────────────
df['Date'] = pd.to_datetime(df['Date'])
df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M').dt.hour
df['Month'] = df['Date'].dt.month
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['IsNight'] = ((df['Hour'] >= 20) | (df['Hour'] <= 6)).astype(int)
df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)

# Target: High severity if Casualties >= 5
df['Severity'] = (df['Casualties'] >= 5).astype(int)

# ── Encode categoricals ────────────────────────────────────────────────────────
cat_cols = ['Location', 'Weather Condition', 'Road Condition', 'Cause']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col])
    encoders[col] = le

feature_cols = ['Location_enc', 'Weather Condition_enc', 'Road Condition_enc',
                'Cause_enc', 'Vehicles Involved', 'Hour', 'Month',
                'DayOfWeek', 'IsNight', 'IsWeekend']

X = df[feature_cols]
y = df['Severity']

# ── Train/test split ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Random Forest ──────────────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"[Random Forest] Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred, target_names=['Low', 'High']))

# ── KMeans hotspot clustering ──────────────────────────────────────────────────
# Use only rows with valid lat/lon (dataset has scrambled coords but useful for demo)
coords = df[['Casualties', 'Vehicles Involved', 'Hour', 'Location_enc']].values
km = KMeans(n_clusters=10, random_state=42, n_init=10)
df['Cluster'] = km.fit_predict(coords)

# ── Save artifacts ─────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/rf_model.pkl")
joblib.dump(encoders, "models/encoders.pkl")
joblib.dump(km, "models/kmeans.pkl")
joblib.dump(feature_cols, "models/feature_cols.pkl")

# ── Save summary stats for dashboard ──────────────────────────────────────────
summary = {
    "total_accidents": int(len(df)),
    "total_casualties": int(df['Casualties'].sum()),
    "avg_casualties": round(df['Casualties'].mean(), 2),
    "high_severity_pct": round(df['Severity'].mean() * 100, 1),
    "accuracy": round(acc * 100, 1),
    "accidents_by_location": df.groupby('Location')['Casualties'].agg(['count','sum']).reset_index()
                               .rename(columns={'count':'accidents','sum':'casualties'})
                               .to_dict(orient='records'),
    "accidents_by_weather": df['Weather Condition'].value_counts().to_dict(),
    "accidents_by_road": df['Road Condition'].value_counts().to_dict(),
    "accidents_by_cause": df['Cause'].value_counts().to_dict(),
    "accidents_by_hour": df.groupby('Hour')['Severity'].agg(['count','mean'])
                           .reset_index().rename(columns={'count':'total','mean':'severity_rate'})
                           .to_dict(orient='records'),
    "accidents_by_month": df.groupby('Month').size().to_dict(),
    "feature_importance": dict(zip(feature_cols, rf.feature_importances_.tolist())),
    "locations": sorted(df['Location'].unique().tolist()),
    "weather_conditions": sorted(df['Weather Condition'].unique().tolist()),
    "road_conditions": sorted(df['Road Condition'].unique().tolist()),
    "causes": sorted(df['Cause'].unique().tolist()),
}

with open("models/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n✅ Model, encoders and summary saved to /models/")
print(f"   Feature importances:")
for feat, imp in zip(feature_cols, rf.feature_importances_):
    print(f"     {feat}: {imp:.4f}")
