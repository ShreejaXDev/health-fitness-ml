import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

# ----------------------------
# PATH SETUP
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "health_fitness_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# ----------------------------
# LOAD DATASET
# ----------------------------
df = pd.read_csv(DATASET_PATH)
print("Dataset loaded successfully")
print(df.head())

# ----------------------------
# FEATURE SELECTION
# ----------------------------
X = df[
    ["age", "gender", "height_cm", "weight_kg",
     "activity_level", "sleep_hours",
     "stress_level", "exercise_minutes"]
]

y_risk = df["health_risk"]
y_calories = df["calories_required"]
y_workout = df["workout_type"]

# ----------------------------
# TRAIN TEST SPLIT
# ----------------------------
X_train, X_test, y_risk_train, y_risk_test = train_test_split(
    X, y_risk, test_size=0.2, random_state=42
)

_, _, y_cal_train, y_cal_test = train_test_split(
    X, y_calories, test_size=0.2, random_state=42
)

_, _, y_work_train, y_work_test = train_test_split(
    X, y_workout, test_size=0.2, random_state=42
)

# ----------------------------
# FEATURE SCALING
# ----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

# ----------------------------
# MODEL 1: HEALTH RISK (CLASSIFICATION)
# ----------------------------
risk_model = RandomForestClassifier(n_estimators=100, random_state=42)
risk_model.fit(X_train_scaled, y_risk_train)

y_risk_pred = risk_model.predict(X_test_scaled)

print("\n--- Health Risk Model ---")
print("Accuracy:", accuracy_score(y_risk_test, y_risk_pred))
print(classification_report(y_risk_test, y_risk_pred))
print("Confusion Matrix:\n", confusion_matrix(y_risk_test, y_risk_pred))

joblib.dump(risk_model, os.path.join(MODEL_DIR, "risk_model.pkl"))

# ----------------------------
# MODEL 2: CALORIES REQUIRED (REGRESSION)
# ----------------------------
calorie_model = LinearRegression()
calorie_model.fit(X_train_scaled, y_cal_train)

y_cal_pred = calorie_model.predict(X_test_scaled)
rmse = np.sqrt(mean_squared_error(y_cal_test, y_cal_pred))

print("\n--- Calorie Prediction Model ---")
print("RMSE:", rmse)

joblib.dump(calorie_model, os.path.join(MODEL_DIR, "calorie_model.pkl"))

# ----------------------------
# MODEL 3: WORKOUT TYPE (CLASSIFICATION)
# ----------------------------
workout_model = DecisionTreeClassifier(max_depth=5, random_state=42)
workout_model.fit(X_train_scaled, y_work_train)

y_work_pred = workout_model.predict(X_test_scaled)

print("\n--- Workout Recommendation Model ---")
print("Accuracy:", accuracy_score(y_work_test, y_work_pred))
print(classification_report(y_work_test, y_work_pred))

joblib.dump(workout_model, os.path.join(MODEL_DIR, "workout_model.pkl"))

# ----------------------------
# MODEL 4: USER CLUSTERING (UNSUPERVISED)
# ----------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(scaler.transform(X))

joblib.dump(kmeans, os.path.join(MODEL_DIR, "kmeans_model.pkl"))

print("\nClustering completed")
print(df["cluster"].value_counts())

print("\n✅ All models trained and saved successfully!")
