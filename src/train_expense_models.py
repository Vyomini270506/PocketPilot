import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def train_model():
    processed_path = "data/processed/user_finance_processed.csv"
    model_dir = "models"
    model_path = os.path.join(model_dir, "expense_regressor.pkl")

    if not os.path.exists(processed_path):
        print(
            f"❌ Error: Processed data not found at {processed_path}. Run preprocess.py first."
        )
        return

    print("🔄 Loading processed data...")
    df = pd.read_csv(processed_path)

    # Sort data to ensure chronological lag calculation
    df = df.sort_values(by=["user_id", "month_number"])

    print("📈 Creating sequence features (Lag Features)...")
    # Shift 'total_spend' by 1 month within each user to predict NEXT month's spend
    df["prev_month_spend"] = df.groupby("user_id")["total_spend"].shift(1)
    df["prev_month_burn_rate"] = df.groupby("user_id")["burn_rate"].shift(1)

    # Drop Month 1 rows because they won't have historical lag data
    df = df.dropna().copy()

    # Define high-signal ML features and our Target Variable
    features = [
        "income",
        "savings_goal",
        "is_earner",
        "prev_month_spend",
        "prev_month_burn_rate",
        "total_fixed_spend",
        "essential_ratio",
    ]
    target = "total_spend"

    X = df[features]
    y = df[target]

    # Split into 80% Train and 20% Test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"🤖 Training Random Forest Regressor on {len(X_train)} samples...")
    # Using RandomForest: Robust against outliers, handles non-linear spend patterns beautifully
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Evaluate performance
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\n📊 Model Performance Metrics:")
    print(f"🔹 Root Mean Squared Error (RMSE): ${rmse:.2f}")
    print(f"🔹 R-squared Score (R²): {r2:.4f}")

    # Feature Importance Tracking (Excellent discussion point for interviewers)
    print("\n🔍 Top Feature Importances:")
    importances = model.feature_importances_
    for name, importance in sorted(
        zip(features, importances), key=lambda x: x[1], reverse=True
    ):
        print(f" - {name}: {importance:.4f}")

    # Save trained artifact safely
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\n✅ Model trained successfully and saved to: {model_path}")


if __name__ == "__main__":
    train_model()