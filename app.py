from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

# ----------------------------
# LOAD MODELS
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
risk_model = joblib.load(os.path.join(MODEL_DIR, "risk_model.pkl"))
calorie_model = joblib.load(os.path.join(MODEL_DIR, "calorie_model.pkl"))
workout_model = joblib.load(os.path.join(MODEL_DIR, "workout_model.pkl"))

# ----------------------------
# ROUTES
# ----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        age = int(request.form["age"])
        gender = int(request.form["gender"])
        height_cm = float(request.form["height"])
        weight_kg = float(request.form["weight"])
        activity_level = int(request.form["activity"])
        sleep_hours = float(request.form["sleep"])
        stress_level = int(request.form["stress"])
        exercise_minutes = int(request.form["exercise"])

        user_data = np.array([[ 
            age, gender, height_cm, weight_kg,
            activity_level, sleep_hours,
            stress_level, exercise_minutes
        ]])

        user_scaled = scaler.transform(user_data)

        health_risk = risk_model.predict(user_scaled)[0]
        calories = int(calorie_model.predict(user_scaled)[0])
        workout = workout_model.predict(user_scaled)[0]

        # Mappings
        risk_map = {0: "Low", 1: "Medium", 2: "High"}
        workout_map = {0: "Yoga", 1: "Cardio", 2: "Strength Training"}

        bmi = round(weight_kg / ((height_cm / 100) ** 2), 2)

        return render_template(
            "index.html",
            bmi=bmi,
            risk=risk_map[health_risk],
            calories=calories,
            workout=workout_map[workout]
        )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

