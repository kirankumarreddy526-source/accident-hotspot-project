# 🚨 Road Accident Hotspot Analysis
### Foundations of Data Science Project · VIT

Exploratory & Predictive Analysis of Road Accident Hotspots using a Random Forest classifier
and K-Means clustering on the Global Traffic Accidents dataset (10,000 records).

---

## 📁 Project Structure

```
accident_hotspot_project/
├── data/
│   └── global_traffic_accidents.csv   # Raw dataset
├── models/                            # Auto-generated after training
│   ├── rf_model.pkl
│   ├── encoders.pkl
│   ├── kmeans.pkl
│   ├── feature_cols.pkl
│   └── summary.json
├── templates/
│   └── index.html                     # Dashboard (HTML + CSS + JS)
├── app.py                             # Flask web server
├── train_model.py                     # ML training script
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run in VS Code

### Step 1 — Open the project
```bash
cd accident_hotspot_project
code .
```

### Step 2 — Create a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Train the model (run ONCE)
```bash
python train_model.py
```
This will:
- Load the dataset from `data/`
- Engineer features (hour, month, day of week, night/weekend flags)
- Train a Random Forest classifier (80/20 split)
- Run K-Means clustering (k=10)
- Save all model artifacts to `models/`
- Generate `models/summary.json` for the dashboard

### Step 5 — Start the Flask app
```bash
python app.py
```

### Step 6 — Open the dashboard
```
http://localhost:5000
```

---

## 🧠 ML Model Details

| Component       | Details                                      |
|----------------|----------------------------------------------|
| Algorithm       | Random Forest Classifier                     |
| Trees           | 100 estimators, max_depth=10                 |
| Target          | Severity: HIGH (casualties ≥ 5) / LOW        |
| Features        | Location, Weather, Road, Cause, Vehicles, Hour, Month, DayOfWeek, IsNight, IsWeekend |
| Train/Test      | 80% / 20% (random_state=42)                  |
| Clustering      | K-Means (k=10) for hotspot grouping          |

---

## 📊 Dashboard Sections

1. **Key Metrics** — Total accidents, casualties, severity rate, model accuracy
2. **Exploratory Analysis** — Charts by location, cause, hour, month, weather, road
3. **City Hotspot Ranking** — Ranked table with casualty rate and risk level
4. **Severity Predictor** — Enter parameters to get a live ML prediction
5. **Model Insights** — Feature importance, architecture summary

---

## 🗂️ Dataset Columns

| Column            | Description                         |
|------------------|-------------------------------------|
| Accident ID       | Unique identifier                   |
| Date              | YYYY-MM-DD                          |
| Time              | HH:MM                               |
| Location          | City, Country                       |
| Latitude          | GPS coordinate                      |
| Longitude         | GPS coordinate                      |
| Weather Condition | Rain, Clear, Fog, Snow, Storm, Hail |
| Road Condition    | Dry, Wet, Icy, Snowy, Gravel, Under Construction |
| Vehicles Involved | 1–5                                 |
| Casualties        | 0–10                                |
| Cause             | Drunk Driving, Speeding, Reckless Driving, Distracted Driving, Mechanical Failure, Weather Conditions |
