import pandas as pd
import numpy as np
import random
import os

# Ensure dataset folder exists
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

if not os.path.exists(DATASET_DIR):
    os.makedirs(DATASET_DIR)

# Reproducibility
np.random.seed(42)

rows = []

for _ in range(500):
    age = random.randint(18, 60)
    gender = random.choice([0, 1])  # 0 = Female, 1 = Male
    height_cm = round(random.uniform(150, 190), 1)
    weight_kg = round(random.uniform(45, 100), 1)
    activity_level = random.choice([1, 2, 3])  # Low, Medium, High
    sleep_hours = round(random.uniform(4, 9), 1)
    stress_level = random.randint(1, 5)
    exercise_minutes = random.randint(0, 120)
    calories_intake = random.randint(1500, 3200)

    # BMI Calculation
    height_m = height_cm / 100
    bmi = round(weight_kg / (height_m ** 2), 2)

    # Health Risk
    if bmi >= 30 or stress_level >= 4:
        health_risk = 2
    elif bmi < 18.5:
        health_risk = 1
    else:
        health_risk = 0

    # Calories Required
    base_calories = 22 * weight_kg
    if activity_level == 1:
        calories_required = base_calories + 200
    elif activity_level == 2:
        calories_required = base_calories + 400
    else:
        calories_required = base_calories + 600

    calories_required = int(calories_required)

    # Workout Recommendation
    if stress_level >= 4 or activity_level == 1:
        workout_type = 0  # Yoga
    elif bmi >= 25:
        workout_type = 1  # Cardio
    else:
        workout_type = 2  # Strength

    rows.append([
        age, gender, height_cm, weight_kg, activity_level,
        sleep_hours, stress_level, exercise_minutes,
        calories_intake, bmi,
        health_risk, calories_required, workout_type
    ])

columns = [
    "age", "gender", "height_cm", "weight_kg", "activity_level",
    "sleep_hours", "stress_level", "exercise_minutes",
    "calories_intake", "bmi",
    "health_risk", "calories_required", "workout_type"
]

df = pd.DataFrame(rows, columns=columns)

# Save CSV
csv_path = os.path.join(DATASET_DIR, "health_fitness_data.csv")
df.to_csv(csv_path, index=False)

print("✅ Dataset created successfully!")
print(f"📂 Location: {csv_path}")
print(df.head())
