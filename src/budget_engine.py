import os
import joblib
import pandas as pd


def generate_personalized_budget(user_sample):
    income = user_sample["income"]
    cluster_id = user_sample["cluster_id"]

    # Initialize allocation weights based on K-Means behavioral clustering
    if cluster_id == 0:
        # Paycheck-to-paycheck / Non-earning profile: Focus entirely on survival
        savings_target = income * 0.02
        rent_target = 0
        emi_target = 0
        bills_target = income * 0.22
        grocery_target = income * 0.32
        food_target = income * 0.22
        shopping_target = income * 0.08
        travel_target = income * 0.09
        misc_target = income * 0.05

    elif cluster_id == 2:
        # Stable Core / Mid-Career Professionals: Balanced Allocation Matrix
        savings_target = income * 0.25
        rent_target = income * 0.22
        emi_target = income * 0.08
        bills_target = income * 0.10
        grocery_target = income * 0.12
        food_target = income * 0.09
        shopping_target = income * 0.06
        travel_target = income * 0.05
        misc_target = income * 0.03

    else:
        # Cluster 1: High-Income Wealth Accumulators: High discretionary room
        savings_target = income * 0.30
        rent_target = income * 0.20
        emi_target = income * 0.05
        bills_target = income * 0.10
        grocery_target = income * 0.10
        food_target = income * 0.09
        shopping_target = income * 0.08
        travel_target = income * 0.05
        misc_target = income * 0.03

    return {
        "savings_target": round(savings_target),
        "rent_limit": round(rent_target),
        "emi_limit": round(emi_target),
        "bills_limit": round(bills_target),
        "grocery_limit": round(grocery_target),
        "food_limit": round(food_target),
        "shopping_limit": round(shopping_target),
        "travel_limit": round(travel_target),
        "misc_limit": round(misc_target),
    }


def run_budget_engine():
    input_path = "data/processed/user_segments.csv"
    classifier_path = "models/overspend_classifier.pkl"

    if not os.path.exists(input_path) or not os.path.exists(classifier_path):
        print("❌ Error: Dependencies missing. Complete previous steps first.")
        return

    print("🔄 Loading engine configurations and user segments...")
    df = pd.read_csv(input_path)
    classifier = joblib.load(classifier_path)

    # Pick a random sample row to test the optimization architecture
    sample_user = df.sample(1, random_state=42).iloc[0]

    # Reconstruct the mid-month mock tracking array for the early warning classifier
    mid_month_variable = round(sample_user["total_variable_spend"] * 0.52, 2)
    mid_month_total = sample_user["total_fixed_spend"] + mid_month_variable

    feature_vector = pd.DataFrame(
        [
            [
                sample_user["income"],
                sample_user["savings_goal"],
                sample_user["cluster_id"],
                sample_user["total_fixed_spend"],
                mid_month_variable,
                mid_month_total,
            ]
        ],
        columns=[
            "income",
            "savings_goal",
            "cluster_id",
            "total_fixed_spend",
            "mid_month_variable_spend",
            "mid_month_total_spend",
        ],
    )

    overspend_risk = classifier.predict(feature_vector)[0]
    budget_plan = generate_personalized_budget(sample_user)

    print(f"\n🎯 [User ID: {sample_user['user_id']}] Financial Audit Matrix")
    print(f"🔹 Profile Archetype: Cluster {sample_user['cluster_id']}")
    print(f"🔹 Verified Income: ₹{sample_user['income']}")
    print(f"🔹 End-of-Month Overspend Alert Flag: {overspend_risk}")

    print("\n📋 Optimized Monthly Budget Boundaries Allocations:")
    for key, value in budget_plan.items():
        print(f" 🔸 {key.replace('_', ' ').title()}: ₹{value}")


if __name__ == "__main__":
    run_budget_engine()