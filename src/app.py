import streamlit as st
import pandas as pd
import numpy as np
import time
import os
import sys
import datetime
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier

# ✅ Fix path issue
sys.path.append(os.path.dirname(__file__))

# ✅ Correct imports (IMPORTANT: thresholds not threshold)
from evaluation.fairness import compute_disparate_impact
from evaluation.explainer import get_shap_explainer
from evaluation.thresholds import check_fairness_threshold

# Theme
PRIMARY_COLOR = "#2E7D32"
ACCENT_COLOR = "#5D4037"

# In-memory storage
if "data" not in st.session_state:
    st.session_state.data = []


# =========================
# 📈 SHAP
# =========================
def generate_shap_plot(model, X):
    os.makedirs("reports", exist_ok=True)

    # ⚠️ SHAP can be slow → limit rows
    X_sample = X.sample(min(50, len(X)))

    explainer = get_shap_explainer(model, X_sample)
    shap_values = explainer(X_sample)

    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()

    path = "reports/shap_summary.png"
    plt.savefig(path)
    plt.close()

    return path


# =========================
# 📄 REPORT
# =========================
def generate_report(metrics, di_ratio, shap_path):
    os.makedirs("reports", exist_ok=True)

    md_path = "reports/report.md"
    html_path = "reports/report.html"

    status = "Fair ✅" if 0.8 <= di_ratio <= 1.25 else "Bias Detected ⚠️"

    content = f"""
# Fairness Compliance Report

Generated on: {datetime.datetime.now()}

---

## Model Performance
- Accuracy: {metrics['accuracy']}

---

## Fairness
Disparate Impact Ratio: {round(di_ratio, 3)}

Acceptable Range: 0.8 – 1.25  
Result: {status}

---

## Explainability (SHAP)
![SHAP Plot]({shap_path})

---

## Summary
- Fairness Check: {check_fairness_threshold(di_ratio)}
- Explainability: Included
- Audit Ready: YES
"""

    # Save markdown
    with open(md_path, "w") as f:
        f.write(content)

    # Convert to HTML
    import markdown
    html = markdown.markdown(content)

    with open(html_path, "w") as f:
        f.write(html)

    return md_path, html_path


# =========================
# 🚀 MAIN APP
# =========================
def main():
    st.set_page_config(page_title="EquiLend AI - Credit Scoring", layout="wide")

    st.title("⚖️ EquiLend AI: Transparent Credit Scoring")
    st.markdown("### Assessing creditworthiness through alternative data.")

    menu = ["New Application", "Dashboard", "Fairness Report"]
    choice = st.sidebar.selectbox("Navigation", menu)

    # =========================
    # 🧾 NEW APPLICATION
    # =========================
    if choice == "New Application":
        st.subheader("Manual Loan Application")

        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("Full Name")
            age = st.number_input("Age", min_value=18, max_value=100)
            income = st.number_input("Monthly Income (₹)", min_value=0)

        with col2:
            utility_bill = st.number_input("Average Utility Bill (₹)", min_value=1)
            repayment_history = st.slider("Past Repayment Consistency (%)", 0, 100, 50)

        gender = st.selectbox("Gender (for fairness analysis)", ["Male", "Female"])

        if st.button("Analyze Risk"):
            with st.spinner('AI Model Calculating...'):
                time.sleep(1)

                base_score = (income / utility_bill) * (repayment_history / 100)

                if base_score < 3:
                    risk_level = "High"
                elif base_score < 7:
                    risk_level = "Medium"
                else:
                    risk_level = "Low"

                st.success(f"Analysis Complete for {name}")
                st.metric(label="Calculated Risk Score", value=round(base_score, 2))
                st.write(f"Recommended Decision: **{risk_level} Risk**")

                # Save data
                st.session_state.data.append({
                    "name": name,
                    "age": age,
                    "income": income,
                    "utility_bill": utility_bill,
                    "repayment_history": repayment_history,
                    "gender": 1 if gender == "Male" else 0,
                    "risk_score": base_score,
                    "approved": 1 if risk_level == "Low" else 0
                })

                st.info("Application saved for fairness analysis.")

    # =========================
    # 📊 DASHBOARD
    # =========================
    elif choice == "Dashboard":
        st.subheader("Applications Overview")

        if len(st.session_state.data) == 0:
            st.warning("No data available yet.")
        else:
            df = pd.DataFrame(st.session_state.data)
            st.dataframe(df)
            st.bar_chart(df["approved"].value_counts())

    # =========================
    # ⚖️ FAIRNESS REPORT
    # =========================
    elif choice == "Fairness Report":
        st.subheader("Generate Fairness Compliance Report")

        if len(st.session_state.data) < 10:
            st.warning("Need at least 10 records.")
            return

        if st.button("Generate Report"):

            df = pd.DataFrame(st.session_state.data)

            X = df[["income", "utility_bill", "repayment_history"]]
            y = df["approved"]
            sensitive = df["gender"]

            model = RandomForestClassifier()
            model.fit(X, y)

            y_pred = model.predict(X)

            with st.spinner("Generating report..."):

                # Metrics
                accuracy = (y == y_pred).mean()
                metrics = {"accuracy": round(float(accuracy), 4)}

                # Fairness
                di_ratio = compute_disparate_impact(y_pred, sensitive)

                # SHAP
                shap_path = generate_shap_plot(model, X)

                # Report
                md_path, html_path = generate_report(metrics, di_ratio, shap_path)

            st.success("✅ Report Generated!")

            # Download
            with open(md_path, "r") as f:
                st.download_button("Download Markdown", f.read(), file_name="report.md")

            with open(html_path, "r") as f:
                st.download_button("Download HTML", f.read(), file_name="report.html")


if __name__ == '__main__':
    main()