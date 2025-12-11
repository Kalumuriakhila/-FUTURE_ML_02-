import os
import tempfile

import streamlit as st

from src.pipeline import run_pipeline


st.set_page_config(page_title="Churn Explorer", layout="wide")

st.title("Churn Prediction — Explorer")

st.markdown("Upload a churn CSV and run the training + evaluation pipeline.")

uploaded = st.file_uploader("Upload CSV", type=["csv"]) 

if uploaded is not None:
    with tempfile.TemporaryDirectory() as td:
        csv_path = os.path.join(td, "uploaded.csv")
        with open(csv_path, "wb") as f:
            f.write(uploaded.getbuffer())

        out_dir = os.path.join(td, "outputs")
        st.info("Running pipeline (this may take a minute)...")
        try:
            run_pipeline(csv_path, out_dir=out_dir)
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
        else:
            st.success("Pipeline finished — results below.")
            # Show metrics and plots
            plots_dir = os.path.join(out_dir, "plots")
            models_dir = os.path.join(out_dir, "models")

            st.header("Confusion Matrices")
            cols = st.columns(2)
            imgs = [f for f in os.listdir(plots_dir) if f.endswith("confusion.png")]
            for i, img in enumerate(imgs):
                with cols[i % 2]:
                    st.image(os.path.join(plots_dir, img), caption=img)

            st.header("Feature Importances")
            imgs = [f for f in os.listdir(plots_dir) if "feature_importance" in f]
            for img in imgs:
                st.image(os.path.join(plots_dir, img), caption=img)

            st.header("Metrics")
            metric_files = [f for f in os.listdir(plots_dir) if f.endswith("_metrics.txt") or f.endswith("metrics.txt")]
            # metrics files were saved at plots_dir earlier
            metric_files = [f for f in os.listdir(out_dir) if f.endswith("_metrics.txt")]
            for mf in metric_files:
                st.subheader(mf)
                with open(os.path.join(out_dir, mf), "r") as fh:
                    st.text(fh.read())

            st.header("Saved Models")
            for m in os.listdir(models_dir):
                st.write(m)

            st.info("Download the `outputs` directory if you want to keep artifacts — the temporary folder is ephemeral.")
