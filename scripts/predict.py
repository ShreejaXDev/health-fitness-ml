import numpy as np
import joblib
import os

# ----------------------------
# PATH SETUP
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load saved models
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
risk_model = joblib.load(os.path.join(MODEL_DIR, "risk_model.pkl"))
calorie_model = joblib.load(os.path.join(MODEL_DIR, "calorie_model.pkl"))
workout_model = joblib.load(os.path.join(MODEL_DIR, "workout_model.pkl"))
kmeans_model = joblib.load(os.path.join(MODEL_DIR, "kmeans_model.pkl"))

# ----------------------------
# USER INPUT
# ----------------------------
print("\nEnter your details:")

age = int(input("Age: "))
gender = int(input("Gender (0 = Female, 1 = Male): "))
height_cm = float(input("Height (cm): "))
weight_kg = float(input("Weight (kg): "))
activity_level = int(input("Activity Level (1 = Low, 2 = Medium, 3 = High): "))
sleep_hours = float(input("Sleep Hours: "))
stress_level = int(input("Stress Level (1–5): "))
exercise_minutes = int(input("Daily Exercise Minutes: "))

# Prepare input array
user_data = np.array([[ 
    age, gender, height_cm, weight_kg,
    activity_level, sleep_hours,
    stress_level, exercise_minutes
]])

# Scale input
user_data_scaled = scaler.transform(user_data)

# ----------------------------
# PREDICTIONS
# ----------------------------
health_risk = risk_model.predict(user_data_scaled)[0]
calories_required = int(calorie_model.predict(user_data_scaled)[0])
workout_type = workout_model.predict(user_data_scaled)[0]
cluster = kmeans_model.predict(user_data_scaled)[0]

# ----------------------------
# RESULT MAPPING
# ----------------------------
risk_map = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
workout_map = {0: "Yoga", 1: "Cardio", 2: "Strength Training"}

# BMI calculation (for explanation)
height_m = height_cm / 100
bmi = round(weight_kg / (height_m ** 2), 2)

# ----------------------------
# DISPLAY RESULTS
# ----------------------------
print("\n📊 HEALTH & FITNESS ANALYSIS RESULT")
print("----------------------------------")
print(f"BMI: {bmi}")
print(f"Health Risk Level: {risk_map[health_risk]}")
print(f"Recommended Daily Calories: {calories_required} kcal")
print(f"Suggested Workout Type: {workout_map[workout_type]}")
print(f"User Fitness Cluster: {cluster}")

# Safety message
if bmi > 32:
    print("\n⚠️ Warning: High BMI detected. Medical consultation is advised.")
else:
    print("\n✅ You are fit to follow the suggested plan.")
