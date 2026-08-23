"""
app.py - Flask backend for Accident Hotspot Analysis Dashboard
"""

from flask import Flask, render_template, request, jsonify
import joblib, json, numpy as np

app = Flask(__name__)

# ── Load artifacts ─────────────────────────────────────────────────────────────
model      = joblib.load("models/rf_model.pkl")
encoders   = joblib.load("models/encoders.pkl")
feat_cols  = joblib.load("models/feature_cols.pkl")

with open("models/summary.json") as f:
    SUMMARY = json.load(f)


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", summary=SUMMARY)


@app.route("/api/summary")
def api_summary():
    return jsonify(SUMMARY)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    try:
        location   = data["location"]
        weather    = data["weather"]
        road       = data["road"]
        cause      = data["cause"]
        vehicles   = int(data["vehicles"])
        hour       = int(data["hour"])
        month      = int(data.get("month", 6))
        dow        = int(data.get("dow", 2))

        loc_enc  = int(encoders["Location"].transform([location])[0])
        wth_enc  = int(encoders["Weather Condition"].transform([weather])[0])
        rd_enc   = int(encoders["Road Condition"].transform([road])[0])
        ca_enc   = int(encoders["Cause"].transform([cause])[0])
        is_night   = 1 if (hour >= 20 or hour <= 6) else 0
        is_weekend = 1 if dow >= 5 else 0

        import pandas as pd
        features = pd.DataFrame([[loc_enc, wth_enc, rd_enc, ca_enc,
                                   vehicles, hour, month, dow, is_night, is_weekend]],
                                 columns=feat_cols)

        pred       = int(model.predict(features)[0])
        prob       = model.predict_proba(features)[0].tolist()
        severity   = "HIGH" if pred == 1 else "LOW"
        confidence = round(max(prob) * 100, 1)

        risk_factors = []
        if weather in ["Storm", "Fog", "Snow"]:
            risk_factors.append(f"Adverse weather ({weather}) significantly raises risk")
        if road in ["Icy", "Snowy", "Under Construction"]:
            risk_factors.append(f"Poor road condition ({road}) increases accident probability")
        if cause in ["Drunk Driving", "Reckless Driving"]:
            risk_factors.append(f"{cause} is one of the top causes in this dataset")
        if is_night:
            risk_factors.append("Night hours (8 PM – 6 AM) show elevated severity rates")
        if vehicles >= 4:
            risk_factors.append("Multi-vehicle accidents tend to have higher casualties")

        return jsonify({
            "severity": severity,
            "confidence": confidence,
            "prob_low": round(prob[0] * 100, 1),
            "prob_high": round(prob[1] * 100, 1),
            "risk_factors": risk_factors
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
