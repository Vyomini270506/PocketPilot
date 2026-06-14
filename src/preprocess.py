import os
import pandas as pd


def preprocess_data():
    raw_path = "data/raw/user_finance_data.csv"
    processed_dir = "data/processed"
    processed_path = os.path.join(processed_dir, "user_finance_processed.csv")

    # Check if raw data exists
    if not os.path.exists(raw_path):
        print(f"❌ Error: Raw data not found at {raw_path}. Run generate_data.py first.")
        return

    print("🔄 Loading raw financial data...")
    df = pd.read_csv(raw_path)

    print("🛠️ Engineering features...")

    # 1. Separate Fixed vs Variable Aggregations
    fixed_cols = [
        "rent",
        "electricity",
        "internet",
        "subscriptions",
        "gas_bill",
        "emi",
        "fixed_transport",
        "fixed_medical",
        "fixed_grocery",
        "fixed_education",
        "gym",
        "fixed_misc",
    ]
    variable_cols = [
        "food",
        "variable_transport",
        "shopping",
        "entertainment",
        "education_supplies",
        "variable_medical",
        "insurance",
        "variable_misc",
    ]

    df["total_fixed_spend"] = df[fixed_cols].sum(axis=1)
    df["total_variable_spend"] = df[variable_cols].sum(axis=1)

    # 2. Burn Rate: Spending relative to income (Handling divide by zero just in case)
    df["burn_rate"] = (df["total_spend"] / df["income"]).round(4)

    # 3. Savings Slack: How much money is left over after spending vs their Goal
    # Positive = Surpassed goal, Negative = Dipped into savings / missed goal
    df["actual_savings"] = df["income"] - df["total_spend"]
    df["savings_slack"] = df["actual_savings"] - df["savings_goal"]

    # 4. Essential Ratio: Essentials (Fixed + Food + Med) vs Total Spend
    # High ratio = tight lifestyle; Low ratio = high disposable/discretionary spending
    essentials = (
        df["total_fixed_spend"] + df["food"] + df["variable_medical"]
    )
    df["essential_ratio"] = (essentials / (df["total_spend"] + 1e-5)).round(4)

    # 5. Categorical Encoding (Amazon recruiters love clean numeric formats for models)
    df["is_earner"] = df["user_type"].map({"earning": 1, "non_earning": 0})

    # Save processed dataset
    os.makedirs(processed_dir, exist_ok=True)
    df.to_csv(processed_path, index=False)

    print(f"✅ Preprocessing complete! Processed file saved to: {processed_path}")
    print(f"📊 Processed Dataset Shape: {df.shape}")


if __name__ == "__main__":
    preprocess_data()