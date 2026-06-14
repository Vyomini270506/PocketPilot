import os
import random
import pandas as pd

NUM_USERS = 500
NUM_MONTHS = 12


def generate_user_profile(user_id):
    user_type = random.choice(["earning", "non_earning"])

    if user_type == "non_earning":
        # Low income/allowance lifestyle
        income = random.randint(1500, 4500)
        savings_goal = income * random.uniform(0.02, 0.08)
    else:
        # Standard to high corporate earners
        income = random.randint(35000, 95000)
        savings_goal = income * random.uniform(0.15, 0.30)

    return {
        "user_id": user_id,
        "user_type": user_type,
        "income": income,
        "savings_goal": round(savings_goal),
    }


def generate_monthly_expenses(profile, month):
    income = profile["income"]
    user_type = profile["user_type"]

    # We scale spending thresholds proportional to income to keep it realistic!
    if user_type == "earning":
        # Earners spend roughly 60% - 85% of their income
        target_spend_ratio = random.uniform(0.60, 0.85)
        total_budget = income * target_spend_ratio

        rent = total_budget * random.uniform(0.25, 0.35)
        emi = total_budget * random.uniform(0.05, 0.15)
        bills = total_budget * random.uniform(0.10, 0.15)
        grocery = total_budget * random.uniform(0.10, 0.20)
        food = total_budget * random.uniform(0.08, 0.15)
        shopping = total_budget * random.uniform(0.05, 0.15)
        travel = total_budget * random.uniform(0.05, 0.10)
        misc = total_budget * random.uniform(0.02, 0.08)
    else:
        # Non-earners occasionally dip into credit/savings (spend 90% - 115% of income)
        target_spend_ratio = random.uniform(0.90, 1.15)
        total_budget = income * target_spend_ratio

        rent = 0  # Assume staying with family or student housing subsidized elsewhere
        emi = 0
        bills = total_budget * random.uniform(0.15, 0.25)
        grocery = total_budget * random.uniform(0.25, 0.35)
        food = total_budget * random.uniform(0.15, 0.25)
        shopping = total_budget * random.uniform(0.05, 0.15)
        travel = total_budget * random.uniform(0.05, 0.15)
        misc = total_budget * random.uniform(0.05, 0.10)

    # Cast cleanly to integers
    expenses_only = {
        "rent": int(rent),
        "emi": int(emi),
        "bills": int(bills),
        "grocery": int(grocery),
        "food": int(food),
        "shopping": int(shopping),
        "travel": int(travel),
        "misc": int(misc),
    }

    total_spend = sum(expenses_only.values())

    return {"month_number": month, **expenses_only, "total_spend": total_spend}


def generate_dataset():
    dataset = []
    for user_id in range(1, NUM_USERS + 1):
        profile = generate_user_profile(user_id)
        for month in range(1, NUM_MONTHS + 1):
            expenses = generate_monthly_expenses(profile, month)
            row = {**profile, **expenses}
            dataset.append(row)

    df = pd.DataFrame(dataset)
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/user_finance_data.csv", index=False)
    print("🔄 Fresh, realistic raw data generated successfully!")


if __name__ == "__main__":
    generate_dataset()