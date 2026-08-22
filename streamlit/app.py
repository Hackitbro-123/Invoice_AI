import sys
from pathlib import Path

import streamlit as st

# ============================================================
# PROJECT ROOT / IMPORT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# INFERENCE IMPORTS
# ============================================================

from inferencing.predict_freight import predict_freight_cost
from inferencing.predict_invoice_flag import predict_invoice_flag


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Vendor Invoice Intelligence Portal",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS  (modern refresh: gradients, softer shadows, hover states)
# ============================================================

st.markdown(
    """
<style>

/* ======================================================
   GLOBAL
   ====================================================== */

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #f6f7fb 0%, #eef1f8 100%);
}

.main {
    padding-top: 1rem;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* ======================================================
   SIDEBAR
   ====================================================== */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #eef1f7 100%);
    border-right: 1px solid #e2e6ef;
}

.sidebar-title {
    font-size: 26px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 4px;
}

.sidebar-subtitle {
    font-size: 14px;
    color: #6b7280;
    margin-bottom: 12px;
}

.sidebar-section-title {
    font-size: 18px;
    font-weight: 750;
    color: #111827;
    margin-top: 12px;
    margin-bottom: 10px;
}

.sidebar-impact {
    font-size: 14.5px;
    line-height: 2.0;
    color: #374151;
}

/* ======================================================
   TOP HEADER
   ====================================================== */

.top-bar {
    background: linear-gradient(90deg, #0f1117 0%, #1c1f2b 100%);
    height: 54px;
    border-radius: 0 0 14px 14px;
    margin: -1rem -1rem 1.5rem -1rem;
    display: flex;
    align-items: center;
    padding-left: 28px;
}

.top-bar-label {
    color: #e5e7eb;
    font-weight: 600;
    font-size: 14px;
    letter-spacing: 0.4px;
}

/* ======================================================
   PORTAL HEADER
   ====================================================== */

.portal-header {
    background: #ffffff;
    padding: 34px 38px;
    border-radius: 22px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 8px 28px rgba(17, 24, 39, 0.06);
    margin-bottom: 22px;
}

.portal-title {
    font-size: 38px;
    font-weight: 800;
    color: #111827;
    line-height: 1.2;
    margin-bottom: 8px;
}

.portal-subtitle {
    font-size: 18px;
    font-weight: 600;
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 16px;
}

.portal-description {
    font-size: 16px;
    color: #4b5563;
    line-height: 1.7;
}

.portal-benefits {
    margin-top: 10px;
    font-size: 15.5px;
    color: #374151;
    line-height: 1.9;
}

/* ======================================================
   IMPACT CARDS
   ====================================================== */

.impact-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 22px;
    min-height: 145px;
    box-shadow: 0 4px 16px rgba(17, 24, 39, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.impact-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(17, 24, 39, 0.08);
}

.impact-card-title {
    font-size: 19px;
    font-weight: 750;
    color: #111827;
    margin-bottom: 10px;
}

.impact-card-text {
    font-size: 14.5px;
    color: #6b7280;
    line-height: 1.6;
}

/* ======================================================
   MODULE CONTAINER
   ====================================================== */

.module-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 22px;
    padding: 32px;
    margin-top: 24px;
    box-shadow: 0 8px 28px rgba(17, 24, 39, 0.05);
}

.module-title {
    font-size: 28px;
    font-weight: 800;
    color: #111827;
    line-height: 1.3;
    margin-bottom: 8px;
}

.module-description {
    font-size: 15.5px;
    color: #6b7280;
    line-height: 1.6;
}

/* ======================================================
   OBJECTIVE BOX
   ====================================================== */

.objective-box {
    background: #f8fafc;
    border-left: 5px solid #6366f1;
    border-radius: 14px;
    padding: 18px 22px;
    margin-top: 20px;
    margin-bottom: 24px;
}

.objective-title {
    font-size: 15px;
    font-weight: 750;
    color: #111827;
    margin-bottom: 5px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.objective-text {
    font-size: 15px;
    color: #4b5563;
    line-height: 1.7;
}

/* ======================================================
   INPUT SECTION
   ====================================================== */

.input-heading {
    font-size: 18px;
    font-weight: 750;
    color: #111827;
    margin: 10px 0 12px 0;
}

.input-note {
    background: #f8fafc;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 14px;
    color: #6b7280;
    font-size: 14px;
    line-height: 1.5;
    margin-top: 10px;
}

/* number inputs */
div[data-baseweb="input"] {
    border-radius: 12px !important;
}

/* buttons */
.stButton > button {
    border-radius: 14px;
    font-weight: 700;
    padding: 0.6rem 1.4rem;
    border: none;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.12);
}

/* ======================================================
   RESULT CARDS
   ====================================================== */

.result-success {
    background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
    border: 1px solid #a7f3d0;
    border-radius: 20px;
    padding: 30px;
    margin-top: 25px;
    text-align: center;
}

.result-danger {
    background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
    border: 1px solid #fecaca;
    border-radius: 20px;
    padding: 30px;
    margin-top: 25px;
    text-align: center;
}

.result-label {
    font-size: 15px;
    font-weight: 650;
    color: #4b5563;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.result-value {
    font-size: 38px;
    font-weight: 850;
    color: #111827;
    margin-top: 6px;
}

.result-description {
    font-size: 15px;
    color: #4b5563;
    margin-top: 8px;
    line-height: 1.6;
}

/* ======================================================
   FOOTER
   ====================================================== */

.footer {
    text-align: center;
    color: #9ca3af;
    font-size: 13px;
    margin-top: 45px;
    padding: 20px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# TOP BAR
# ============================================================

st.markdown(
    """
<div class="top-bar">
<span class="top-bar-label">Vendor Invoice Intelligence Portal</span>
</div>
""",
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
<div class="sidebar-title">
🔎 Model Selection
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="sidebar-subtitle">
Choose Prediction Module
</div>
""",
        unsafe_allow_html=True,
    )

    selected_module = st.radio(
        "Choose Prediction Module",
        [
            "🚚 Freight Cost Prediction",
            "🚨 Invoice Manual Approval Flag",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown(
        """
<div class="sidebar-section-title">
Business Impact
</div>

<div class="sidebar-impact">
📈 Improved cost forecasting<br>
🧾 Reduced invoice anomalies<br>
⚙️ Faster finance operations<br>
💰 Reduced financial leakage<br>
👥 Reduced manual workload
</div>
""",
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        """
<div style="font-size:14px; font-weight:700; color:#374151;">
Vendor Invoice Intelligence
</div>

<div style="font-size:13px; color:#6b7280; margin-top:4px;">
AI-powered analytics portal
</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN PORTAL HEADER
# ============================================================

st.markdown(
    """
<div class="portal-header">

<div class="portal-title">
📦 Vendor Invoice Intelligence Portal
</div>

<div class="portal-subtitle">
AI-Driven Freight Cost Prediction &amp; Invoice Risk Flagging
</div>

<div class="portal-description">
This internal analytics portal leverages machine learning to:
</div>

<div class="portal-benefits">
• Forecast freight costs accurately<br>
• Detect risky or abnormal vendor invoices<br>
• Reduce financial leakage and manual workload
</div>

</div>
""",
    unsafe_allow_html=True,
)


# ============================================================
# BUSINESS IMPACT CARDS
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
<div class="impact-card">

<div class="impact-card-title">
📈 Cost Forecasting
</div>

<div class="impact-card-text">
Predict expected freight costs before invoice processing
to support budgeting and procurement planning.
</div>

</div>
""",
        unsafe_allow_html=True,
    )


with col2:
    st.markdown(
        """
<div class="impact-card">

<div class="impact-card-title">
🧾 Invoice Intelligence
</div>

<div class="impact-card-text">
Identify potentially abnormal invoices that may require
additional finance-team review.
</div>

</div>
""",
        unsafe_allow_html=True,
    )


with col3:
    st.markdown(
        """
<div class="impact-card">

<div class="impact-card-title">
⚙️ Operational Efficiency
</div>

<div class="impact-card-text">
Automatically prioritize high-risk invoices while
allowing lower-risk invoices to move faster.
</div>

</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# MODULE 1 — FREIGHT COST PREDICTION
# ============================================================
#
# NOTE: The freight model (train.py -> prepare_features) was fit using
# ONLY the "Dollars" column as X. "Quantity" was never part of training,
# so it must NOT be sent to predict_freight_cost — doing so raises
# "feature names unseen at fit time". The Quantity field has been
# removed from this module for that reason.
# ============================================================

if selected_module == "🚚 Freight Cost Prediction":

    st.markdown(
        """
<div class="module-card">

<div class="module-title">
🚚 Freight Cost Prediction
</div>

<div class="module-description">
Predict the expected freight cost for a vendor invoice
using the invoice dollar value.
</div>

</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="objective-box">

<div class="objective-title">
Objective
</div>

<div class="objective-text">
Predict freight cost for a vendor invoice using
<b>Invoice Dollars</b> to support budgeting,
forecasting, and vendor negotiations.
</div>

</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="input-heading">💰 Invoice Dollars</div>',
        unsafe_allow_html=True,
    )

    dollars = st.number_input(
        "Invoice Dollars",
        min_value=1.0,
        value=18500.0,
        step=100.0,
        label_visibility="collapsed",
    )

    st.markdown(
        """
<div class="input-note">
Enter the invoice value associated with the vendor invoice.
The freight model was trained using Invoice Dollars only.
</div>
""",
        unsafe_allow_html=True,
    )

    st.write("")

    submit_freight = st.button(
        "🔮 Predict Freight Cost",
        type="primary",
    )

    if submit_freight:

        input_data = {
            "Dollars": [dollars],
        }

        try:

            prediction_df = predict_freight_cost(input_data)

            if "Predicted_Freight" not in prediction_df.columns:
                st.error(
                    "The freight inference function did not return "
                    "'Predicted_Freight'."
                )
            else:

                predicted_freight = float(
                    prediction_df["Predicted_Freight"].iloc[0]
                )

                st.markdown(
                    f"""
<div class="result-success">

<div class="result-label">
Predicted Freight Cost
</div>

<div class="result-value">
${predicted_freight:,.2f}
</div>

<div class="result-description">
Estimated freight cost generated by the
trained machine learning model.
</div>

</div>
""",
                    unsafe_allow_html=True,
                )

        except Exception as e:

            st.error(
                f"Unable to generate freight prediction: {e}"
            )


# ============================================================
# MODULE 2 — INVOICE MANUAL APPROVAL FLAG
# ============================================================
#
# This model (train (2).py -> FEATURES) was trained on all five of:
# invoice_quantity, invoice_dollars, Freight, total_item_quantity,
# total_item_dollars — so all five fields are correctly kept here.
# ============================================================

else:

    st.markdown(
        """
<div class="module-card">

<div class="module-title">
🚨 Invoice Manual Approval Prediction
</div>

<div class="module-description">
Determine whether a vendor invoice should be
automatically approved or sent for manual review.
</div>

</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="objective-box">

<div class="objective-title">
Objective
</div>

<div class="objective-text">
Predict whether a vendor invoice should be
<b>flagged for manual approval</b> based on
cost, freight, quantity, and item-level differences.
</div>

</div>
""",
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # INPUT SECTION
    # --------------------------------------------------------

    st.markdown(
        '<div class="input-heading">Invoice Information</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        invoice_quantity = st.number_input(
            "📦 Invoice Quantity",
            min_value=1,
            value=50,
            step=1,
        )

        freight = st.number_input(
            "🚚 Freight Cost",
            min_value=0.0,
            value=1.73,
            step=0.10,
            format="%.2f",
        )

    with col2:

        invoice_dollars = st.number_input(
            "💰 Invoice Dollars",
            min_value=1.0,
            value=352.95,
            step=10.0,
            format="%.2f",
        )

        total_item_quantity = st.number_input(
            "📦 Total Item Quantity",
            min_value=1,
            value=162,
            step=1,
        )

    with col3:

        total_item_dollars = st.number_input(
            "💵 Total Item Dollars",
            min_value=1.0,
            value=2476.0,
            step=10.0,
            format="%.2f",
        )

        st.markdown(
            """
<div class="input-note">
These five features are the same features used
when training the invoice classification model.
</div>
""",
            unsafe_allow_html=True,
        )

    st.write("")

    submit_flag = st.button(
        "🚨 Evaluate Invoice Risk",
        type="primary",
    )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    if submit_flag:

        input_data = {
            "invoice_quantity": [invoice_quantity],
            "invoice_dollars": [invoice_dollars],
            "Freight": [freight],
            "total_item_quantity": [total_item_quantity],
            "total_item_dollars": [total_item_dollars],
        }

        try:

            prediction_df = predict_invoice_flag(input_data)

            if "Predicted_Flag" not in prediction_df.columns:

                st.error(
                    "The invoice inference function did not return "
                    "'Predicted_Flag'."
                )

            else:

                flag_prediction = int(
                    prediction_df["Predicted_Flag"].iloc[0]
                )

                if flag_prediction == 1:

                    st.markdown(
                        """
<div class="result-danger">

<div class="result-label">
Invoice Risk Assessment
</div>

<div class="result-value">
🚨 MANUAL APPROVAL REQUIRED
</div>

<div class="result-description">
This invoice has been classified as
potentially high-risk and should be
reviewed by the finance team.
</div>

</div>
""",
                        unsafe_allow_html=True,
                    )

                else:

                    st.markdown(
                        """
<div class="result-success">

<div class="result-label">
Invoice Risk Assessment
</div>

<div class="result-value">
✅ SAFE FOR AUTO-APPROVAL
</div>

<div class="result-description">
This invoice has been classified as
lower-risk based on the trained model.
</div>

</div>
""",
                        unsafe_allow_html=True,
                    )

        except Exception as e:

            st.error(
                f"Unable to evaluate invoice risk: {e}"
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
<div class="footer">
Vendor Invoice Intelligence Portal
&nbsp; | &nbsp;
Machine Learning Decision Support System
</div>
""",
    unsafe_allow_html=True,
)