import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split


def train_overspend_predictor():
    input_path = "data/processed/user_segments.csv"
    model_dir = "models"
    model_path = os.path.join(model_dir, "overspend_classifier.pkl")

    if not os.path.exists(input_path):
        print(
            f"❌ Error: Segmented data not found at {input_path}. Run cluster_users.py first."
        )
        return

    print("🔄 Loading segmented user financial data...")
    df = pd.read_csv(input_path)

    # Ground Truth: Did they actually overspend by the END of the month?
    df["overspent_flag"] = (df["savings_slack"] < 0).astype(int)

    print("⏳ Simulating Mid-Month (Day 15) features to prevent Data Leakage...")
    # Seed randomness for reproducible simulation
    np.random.seed(42)

    # Introduce real-world uncertainty: On Day 15, we only know a portion of variable spend
    # Users don't spend exactly 50% by mid-month; they spend between 40% and 65% randomly.
    mid_month_factor = np.random.uniform(0.40, 0.65, size=len(df))

    # Create the simulated mid-month features (THE MODEL CANNOT SEE THE FULL MONTHLY SPEND)
    df["mid_month_variable_spend"] = (
        df["total_variable_spend"] * mid_month_factor
    ).round(2)
    df["mid_month_total_spend"] = (
        df["total_fixed_spend"] + df["mid_month_variable_spend"]
    )

    # Features available strictly at mid-month checkpoint
    features = [
        "income",
        "savings_goal",
        "cluster_id",
        "total_fixed_spend",
        "mid_month_variable_spend",
        "mid_month_total_spend",
    ]

    X = df[features]
    y = df["overspent_flag"]

    # Stratified split for balanced target classes
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"🤖 Training Realistic Logistic Regression Predictive Model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # Evaluation
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\n📊 Classifier Performance Metrics (No Leakage):")
    print(f"🔹 Prediction Accuracy: {accuracy:.4f}")
    print("\n📋 Detailed Classification Report:")
    print(classification_report(y_test, predictions))

    # Save realistic model artifact
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"✅ Realistic Overspend Predictor saved to: {model_path}")


if __name__ == "__main__":
    train_overspend_predictor()