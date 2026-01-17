import streamlit as st
import json
import os

st.set_page_config(layout="wide")

st.title("A/B Testing Dashboard for ML Models")

# Load results from analysis script
results_path = "results.json"
if os.path.exists(results_path):
    with open(results_path, "r") as f:
        results = json.load(f)

    st.header("Overall Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model A")
        st.metric(
            "Mean Prediction Probability",
            f"{results['model_A']['mean_prediction']:.4f}",
        )
        st.metric("Mean Latency (ms)", f"{results['model_A']['mean_latency']:.2f}")
        st.caption(f"Number of requests: {results['model_A']['N']}")

    with col2:
        st.subheader("Model B")
        st.metric(
            "Mean Prediction Probability",
            f"{results['model_B']['mean_prediction']:.4f}",
        )
        st.metric("Mean Latency (ms)", f"{results['model_B']['mean_latency']:.2f}")
        st.caption(f"Number of requests: {results['model_B']['N']}")

    st.header("Statistical Significance")
    if results.get("p_value_prediction") is not None:
        st.write(f"**Prediction T-test p-value:** {results['p_value_prediction']:.4f}")
        if results["p_value_prediction"] < 0.05:
            st.success(
                "Observed difference in prediction is statistically significant (p < 0.05)."
            )
        else:
            st.info(
                "Observed difference in prediction is NOT statistically significant (p >= 0.05)."
            )
    else:
        st.warning("Not enough data for statistical test on prediction.")

    if results.get("p_value_latency") is not None:
        st.write(f"**Latency T-test p-value:** {results['p_value_latency']:.4f}")
        if results["p_value_latency"] < 0.05:
            st.success(
                "Observed difference in latency is statistically significant (p < 0.05)."
            )
        else:
            st.info(
                "Observed difference in latency is NOT statistically significant (p >= 0.05)."
            )
    else:
        st.warning("Not enough data for statistical test on latency.")

    st.markdown("---")
    st.write("Run the analysis script to update results.")

else:
    st.warning("Analysis results not found. Please run the analysis pipeline first.")
