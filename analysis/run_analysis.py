import pandas as pd
import sqlite3
from scipy import stats
import json
import os

DB_PATH = os.getenv("DB_PATH", "../data/ab_test_logs.db")


def run_analysis():
    if not os.path.exists(DB_PATH):
        print("Database not found. Please run the API first to generate logs.")
        return

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()

    if df.empty:
        print("No data in database.")
        return

    print("--- A/B Test Results ---")

    # Analyze Model A
    df_A = df[df["model_variant"] == "A"]
    if not df_A.empty:
        mean_pred_A = df_A["prediction"].mean()
        mean_latency_A = df_A["latency_ms"].mean()
        print(
            f"Model A: Mean Prediction Probability = {mean_pred_A:.4f}, Mean Latency = {mean_latency_A:.2f} ms, N = {len(df_A)}"
        )
    else:
        mean_pred_A = mean_latency_A = 0

    # Analyze Model B
    df_B = df[df["model_variant"] == "B"]
    if not df_B.empty:
        mean_pred_B = df_B["prediction"].mean()
        mean_latency_B = df_B["latency_ms"].mean()
        print(
            f"Model B: Mean Prediction Probability = {mean_pred_B:.4f}, Mean Latency = {mean_latency_B:.2f} ms, N = {len(df_B)}"
        )
    else:
        mean_pred_B = mean_latency_B = 0

    # Statistical significance tests
    p_value_pred = None
    p_value_latency = None
    if len(df_A) > 1 and len(df_B) > 1:
        _, p_value_pred = stats.ttest_ind(
            df_A["prediction"], df_B["prediction"], equal_var=False
        )
        _, p_value_latency = stats.ttest_ind(
            df_A["latency_ms"], df_B["latency_ms"], equal_var=False
        )
        print(f"Prediction T-test: p-value = {p_value_pred:.4f}")
        print(f"Latency T-test: p-value = {p_value_latency:.4f}")
        print("(Significant if p < 0.05)")
    else:
        print("Not enough data for statistical tests.")

    # Save results for dashboard
    results = {
        "model_A": {
            "mean_prediction": mean_pred_A,
            "mean_latency": mean_latency_A,
            "N": len(df_A),
        },
        "model_B": {
            "mean_prediction": mean_pred_B,
            "mean_latency": mean_latency_B,
            "N": len(df_B),
        },
        "p_value_prediction": p_value_pred,
        "p_value_latency": p_value_latency,
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=4)
    print("Results saved to results.json")


if __name__ == "__main__":
    run_analysis()
