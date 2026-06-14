import os
import random
import pandas as pd

# ---------------- CONSTANTS ---------------- #

NUM_USERS = 500
NUM_MONTHS = 12

USER_TYPES = ["earning", "non_earning"]


# ---------------- USER PROFILE ---------------- #


def generate_user_profile(user_id):
    user_type = random.choice(USER_TYPES)

    if user_type == "non_earning":
        income = random.randint(1000, 10000)
        savings_goal = income * random.uniform(0.05, 0.15)
    else:
        income = random.randint(20000, 100000)
        savings_goal = income * random.uniform(0.10, 0.30)

    return {
        "user_id": user_id,
        "user_type": user_type,
        "income": income,
        "savings_goal": round(savings_goal),
    }


# ---------------- MONTHLY EXPENSES ---------------- #


def generate_monthly_expenses(profile, month):
    income = profile["income"]
    user_type = profile["user_type"]

    # Fixed expenses (monthly recurring)
    if user_type == "earning":
        rent = random.randint(0, int(income * 0.30))
        electricity = random.randint(200, 2000)
        internet = random.randint(300, 1500)
        subscriptions = random.randint(0, 1000)
        gas_bill = random.randint(0, 1200)
        emi = random.randint(0, int(income * 0.20))
        fixed_transport = random.randint(0, 3000)
        fixed_medical = random.randint(0, 1000)
        fixed_grocery = random.randint(1000, 6000)
        fixed_education = random.randint(0, 5000)
        gym = random.randint(0, 2000)
        fixed_misc = random.randint(0, 3000)
    else:
        rent = 0
        electricity = random.randint(0, 500)
        internet = random.randint(100, 700)
        subscriptions = random.randint(0, 500)
        gas_bill = random.randint(0, 500)
        emi = 0
        fixed_transport = random.randint(0, 1000)
        fixed_medical = random.randint(0, 500)
        fixed_grocery = random.randint(500, 3000)
        # Prevent crash if income is too low for fixed grocery lower bound
        fixed_grocery = min(fixed_grocery, income)
        fixed_education = random.randint(500, 5000)
        fixed_education = min(fixed_education, income)
        gym = random.randint(0, 1000)
        fixed_misc = random.randint(0, 1000)

    # Variable expenses (day-wise)
    # Added max() protections to ensure upper bound is never less than lower bound
    food_upper = max(500, int(income * 0.20))
    food = random.randint(500, food_upper)

    variable_transport = random.randint(0, max(0, int(income * 0.08)))
    shopping = random.randint(0, max(0, int(income * 0.15)))
    entertainment = random.randint(0, max(0, int(income * 0.10)))
    education_supplies = random.randint(0, max(0, int(income * 0.08)))
    variable_medical = random.randint(0, max(0, int(income * 0.05)))
    insurance = random.randint(0, max(0, int(income * 0.08)))
    variable_misc = random.randint(0, max(0, int(income * 0.07)))

    expenses_only = {
        "rent": rent,
        "electricity": electricity,
        "internet": internet,
        "subscriptions": subscriptions,
        "gas_bill": gas_bill,
        "emi": emi,
        "fixed_transport": fixed_transport,
        "fixed_medical": fixed_medical,
        "fixed_grocery": fixed_grocery,
        "fixed_education": fixed_education,
        "gym": gym,
        "fixed_misc": fixed_misc,
        "food": food,
        "variable_transport": variable_transport,
        "shopping": shopping,
        "entertainment": entertainment,
        "education_supplies": education_supplies,
        "variable_medical": variable_medical,
        "insurance": insurance,
        "variable_misc": variable_misc,
    }

    total_spend = sum(expenses_only.values())

    # Combine everything neatly
    return {"month_number": month, **expenses_only, "total_spend": total_spend}


# ---------------- DATASET GENERATION ---------------- #


def generate_dataset():
    dataset = []

    for user_id in range(1, NUM_USERS + 1):
        profile = generate_user_profile(user_id)

        for month in range(1, NUM_MONTHS + 1):
            expenses = generate_monthly_expenses(profile, month)
            row = {**profile, **expenses}
            dataset.append(row)

    df = pd.DataFrame(dataset)

    # Ensure output directory exists to avoid FileNotFoundError
    os.makedirs("data/raw", exist_ok=True)

    df.to_csv("data/raw/user_finance_data.csv", index=False)
    print("Dataset generated successfully!")


# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    generate_dataset()