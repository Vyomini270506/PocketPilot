import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def cluster_users():
    processed_path = "data/processed/user_finance_processed.csv"
    model_dir = "models"
    cluster_model_path = os.path.join(model_dir, "user_clusters.pkl")
    scaler_path = os.path.join(model_dir, "cluster_scaler.pkl")
    output_data_path = os.path.join(
        "data/processed", "user_segments.csv"
    )

    if not os.path.exists(processed_path):
        print(
            f"❌ Error: Processed data not found at {processed_path}. Run preprocess.py first."
        )
        return

    print("🔄 Loading processed data...")
    df = pd.read_csv(processed_path)

    print("📊 Aggregating financial behavior profiles per user...")
    # Group by user to capture overall behavioral averages
    user_profiles = (
        df.groupby("user_id")
        .agg(
            {
                "income": "first",
                "is_earner": "first",
                "total_spend": "mean",
                "total_fixed_spend": "mean",
                "total_variable_spend": "mean",
                "burn_rate": "mean",
                "essential_ratio": "mean",
            }
        )
        .reset_index()
    )

    # Core features for clustering behavioral habits
    cluster_features = [
        "income",
        "total_spend",
        "burn_rate",
        "essential_ratio",
    ]
    X = user_profiles[cluster_features]

    print("⚖️ Scaling features for K-Means...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Grouping into 3 clear consumer archetypes
    num_clusters = 3
    print(f"🤖 Training K-Means Cluster Engine (K={num_clusters})...")
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    user_profiles["cluster_id"] = kmeans.fit_predict(X_scaled)

    print("\n🔍 Analyzing Generated Financial Personas:")
    cluster_summary = (
        user_profiles.groupby("cluster_id")[cluster_features]
        .mean()
        .round(2)
    )
    print(cluster_summary)

    # Save models and scaling pipelines
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(kmeans, cluster_model_path)
    joblib.dump(scaler, scaler_path)

    # Map the cluster assignments back to the main monthly dataset
    user_cluster_map = user_profiles[["user_id", "cluster_id"]]
    df_with_clusters = df.merge(user_cluster_map, on="user_id", how="left")
    df_with_clusters.to_csv(output_data_path, index=False)

    print(f"\n✅ User segments mapped and saved to: {output_data_path}")
    print(f"✅ Clustering artifacts saved inside directory: '{model_dir}/'")


if __name__ == "__main__":
    cluster_users()