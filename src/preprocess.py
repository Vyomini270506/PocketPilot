import os
import pandas as pd


def preprocess_data():
    raw_path = "data/raw/user_finance_data.csv"
    processed_dir = "data/processed"
    processed_path = os.path.join(processed_dir, "user_finance_processed.csv")

    if not os.path.exists(raw_path):
        print(f"❌ Error: Raw data not found at {raw_path}. Run generate_data.py first.")
        return

    print("🔄 Loading raw financial data...")
    df = pd.read_csv(raw_path)

    print("🛠️ Engineering features...")

    # 1. Map columns according to our simplified, error-free structure
    fixed_cols = ["rent", "emi", "bills", "grocery"]
    variable_cols = ["food", "shopping", "travel", "misc"]

    df["total_fixed_spend"] = df[fixed_cols].sum(axis=1)
    df["total_variable_spend"] = df[variable_cols].sum(axis=1)

    # 2. Burn Rate: Spending relative to income
    df["burn_rate"] = (df["total_spend"] / df["income"]).round(4)

    # 3. Savings Slack: Money left over vs their target goal
    df["actual_savings"] = df["income"] - df["total_spend"]
    df["savings_slack"] = df["actual_savings"] - df["savings_goal"]

    # 4. Essential Ratio: Essentials (Fixed Spend + Food) vs Total Spend
    # Handled with 1e-5 to avoid any possibility of zero division errors
    df["essential_ratio"] = (
        (df["total_fixed_spend"] + df["food"]) / (df["total_spend"] + 1e-5)
    ).round(4)

    # 5. Categorical Encoding (Transform text to clean numeric flags)
    df["is_earner"] = df["user_type"].map({"earning": 1, "non_earning": 0})

    # Save processed dataset safely
    os.makedirs(processed_dir, exist_ok=True)
    df.to_csv(processed_path, index=False)

    print(f"✅ Preprocessing complete! Processed file saved to: {processed_path}")
    print(f"📊 Processed Dataset Shape: {df.shape}")


if __name__ == "__main__":
    preprocess_data()