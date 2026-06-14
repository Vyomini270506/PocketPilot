import os
import sys
import time

# Automatically append the 'src' folder path to Python's look-up engine
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Now these imports will resolve instantly from anywhere
from src.budget_engine import run_budget_engine
from src.cluster_users import cluster_users
from src.generate_data import generate_dataset
from src.overspend_predictor import train_overspend_predictor
from src.preprocess import preprocess_data
from src.train_expense_models import train_model


def run_pipeline():
    print("==================================================")
    print("🚀 POCKETPILOT: END-TO-END ML PIPELINE EXECUTOR")
    print("==================================================")

    start_time = time.time()

    # Step 1: Synthesize Raw Matrix Data
    print("\n📦 [STAGE 1/6]: Generating Synthetic Financial Datasets...")
    generate_dataset()

    # Step 2: Clean and Apply Feature Engineering
    print("\n🧹 [STAGE 2/6]: Launching Preprocessing Pipeline...")
    preprocess_data()

    # Step 3: Train Regression Model
    print("\n📈 [STAGE 3/6]: Training Expense Forecasting Regressor...")
    train_model()

    # Step 4: Execute Behavioral Clustering Segmentation
    print("\n🤖 [STAGE 4/6]: Running K-Means Behavioral Persona Engine...")
    cluster_users()

    # Step 5: Train Mid-Month Risk Early Warning Classifier
    print("\n⏳ [STAGE 5/6]: Training Risk Classification Matrix...")
    train_overspend_predictor()

    # Step 6: Trigger Heuristic Recommendation Optimization
    print("\n🎯 [STAGE 6/6]: Querying Personalization Budget Engine...")
    run_budget_engine()

    elapsed_time = time.time() - start_time
    print("\n==================================================")
    print(f"🎉 PIPELINE EXECUTION SUCCESSFUL IN {elapsed_time:.2f} SECONDS!")
    print("==================================================")


if __name__ == "__main__":
    run_pipeline()