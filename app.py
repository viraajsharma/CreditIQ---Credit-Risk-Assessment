
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import shap
print("SHAP version:", shap.__version__)
# --------------------------------------------------
# 1. LOAD MODEL
# --------------------------------------------------

artifact = joblib.load("Models/creditiq_model.pkl")

model = artifact["model"]
print("Model pipeline:")
print(model)

print("Pipeline steps:")
print(model.named_steps.keys())
classifier = model.named_steps["classifier"]

print("Classifier type:", type(classifier))
print("Classifier parameters:")
print(classifier.get_params())
features = artifact["features"]
threshold = artifact["threshold"]


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CreditIQ | Credit Risk Assessment",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div style="
    background: linear-gradient(120deg, #101827, #243b63);
    padding: 30px;
    border-radius: 14px;
    color: white;
">
    <h1 style="margin-bottom: 5px; font-size: 38px;">
        💳 CreditIQ
    </h1>
    <h3 style="font-weight: 400; color: #cbd5e1;">
        Intelligent Credit Risk Assessment System
    </h3>
    <p style="color: #cbd5e1; margin-bottom: 0;">
        Machine Learning-powered borrower risk analysis
        and repayment behaviour insights.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")

st.info(
    "Educational ML prototype — not intended for actual "
    "lending, credit approval, or financial decisions."
)


# --------------------------------------------------
# BORROWER INPUT FORM
# --------------------------------------------------

st.header("Borrower Information")

with st.form("credit_form"):

    # FINANCIAL INFORMATION
    with st.container(border=True):

        st.subheader("💰 Financial Information")
        st.caption(
            "Enter the borrower's financial and credit profile."
        )

        col1, col2 = st.columns(2)

        with col1:

            revolving_utilization = st.number_input(
                "Revolving Utilization",
                min_value=0.0,
                max_value=100000.0,
                value=0.0,
                help="Ratio of revolving credit used to available revolving credit. Values can exceed 1."
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            monthly_income = st.number_input(
                "Monthly Income",
                min_value=0.0,
                max_value=10000000.0,
                value=5000.0
            )

            debt_ratio = st.number_input(
                "Debt Ratio",
                min_value=0.0,
                max_value=1000000.0,
                value=0.0
            )

        with col2:

            open_credit_lines = st.number_input(
                "Open Credit Lines and Loans",
                min_value=0,
                value=5
            )

            real_estate_loans = st.number_input(
                "Real Estate Loans or Lines",
                min_value=0,
                value=0
            )

            dependents = st.number_input(
                "Number of Dependents",
                min_value=0,
                value=0
            )

    st.write("")

    # REPAYMENT HISTORY
    with st.container(border=True):

        st.subheader("📊 Repayment History")
        st.caption(
            "Provide details about the borrower's previous payment delays."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            late_30_59 = st.number_input(
                "30–59 Days Late",
                min_value=0,
                value=0
            )

        with col2:
            late_60_89 = st.number_input(
                "60–89 Days Late",
                min_value=0,
                value=0
            )

        with col3:
            late_90 = st.number_input(
                "90+ Days Late",
                min_value=0,
                value=0
            )

    st.write("")

    # ADDITIONAL INFORMATION
    with st.container(border=True):

        st.subheader("Additional Information")
        st.caption(
            "Indicate whether any borrower information is unavailable."
        )

        income_missing = st.checkbox(
            "Monthly income is unavailable"
        )

        dependents_missing = st.checkbox(
            "Number of dependents is unavailable"
        )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Assess Credit Risk",
        use_container_width=True
    )



# --------------------------------------------------
# 5. PROCESS BORROWER INPUT
# --------------------------------------------------

if submitted:

    # Handle missing values

    monthly_income_value = (
        np.nan if income_missing else monthly_income
    )

    dependents_value = (
        np.nan if dependents_missing else dependents
    )

    # Calculate engineered features

    total_delinquency = (
        late_30_59 + late_60_89 + late_90
    )

    has_previous_delinquency = int(
        total_delinquency > 0
    )

    # Construct borrower data

    borrower_data = {
        'RevolvingUtilizationOfUnsecuredLines': revolving_utilization,
        'age': age,
        'NumberOfTime30-59DaysPastDueNotWorse': late_30_59,
        'DebtRatio': debt_ratio,
        'MonthlyIncome': monthly_income_value,
        'NumberOfOpenCreditLinesAndLoans': open_credit_lines,
        'NumberOfTimes90DaysLate': late_90,
        'NumberRealEstateLoansOrLines': real_estate_loans,
        'NumberOfTime60-89DaysPastDueNotWorse': late_60_89,
        'NumberOfDependents': dependents_value,
        'TotalDelinquencyCount': total_delinquency,
        'DelinquencyCodeAnomaly': 0,
        'HasPreviousDelinquency': has_previous_delinquency
    }

    input_df = pd.DataFrame(
        [borrower_data],
        columns=features
    )


    # --------------------------------------------------
    # 6. BORROWER DATA PREVIEW
    # --------------------------------------------------

    with st.expander("View Borrower Data"):

        st.dataframe(
            input_df,
            use_container_width=True
        )


    # --------------------------------------------------
    # 7. GENERATE MODEL PREDICTION
    # --------------------------------------------------

    default_probability = model.predict_proba(
        input_df
    )[0][1]

    default_percentage = (
        default_probability * 100
    )


    # --------------------------------------------------
    # 8. RISK CLASSIFICATION
    # --------------------------------------------------

    if default_probability < 0.10:

        risk_category = "Low Risk"

    elif default_probability < 0.30:

        risk_category = "Moderate Risk"

    else:

        risk_category = "High Risk"
    
    # SHAP-based individual prediction explanation

    classifier = model.named_steps["classifier"]
    imputer = model.named_steps["imputer"]

    # Apply the same preprocessing used by the trained model
    processed_input = imputer.transform(input_df)

    # Create SHAP explainer
    explainer = shap.TreeExplainer(classifier)

    # Calculate SHAP values
    shap_explanation = explainer(processed_input)

    # Extract contributions for this borrower
    shap_values = shap_explanation.values[0]

    # Create a dataframe for easier interpretation
    shap_df = pd.DataFrame({
        "Feature": features,
        "SHAP Value": shap_values
    })

    # Sort by absolute contribution
    shap_df["Absolute Impact"] = shap_df["SHAP Value"].abs()
    shap_df = shap_df.sort_values(
        by="Absolute Impact",
        ascending=False
    )

    print("\nTop SHAP contributions:")
    print(shap_df.head(10))


   
    # --------------------------------------------------
    # CREDIT RISK ASSESSMENT
    # --------------------------------------------------

    st.divider()

    with st.container(border=True):

        st.header("📊 Credit Risk Assessment")

        st.caption(
            "Machine Learning-based assessment of borrower delinquency risk."
        )

        # Display prediction metrics

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Predicted Default Probability",
                value=f"{default_percentage:.2f}%"
            )

        with col2:
            st.metric(
                label="Risk Classification",
                value=risk_category
            )

        st.write("")

        # Probability progress indicator

        st.markdown("**Predicted Risk Probability**")

        st.progress(float(default_probability))

        st.caption(
            f"The model estimates a {default_percentage:.2f}% "
            "probability of serious delinquency within two years."
        )

        st.divider()

        # Risk-specific explanation

        if risk_category == "Low Risk":

            st.success(
                "LOW RISK — The model predicts a relatively low "
                "probability of serious delinquency."
            )

        elif risk_category == "Moderate Risk":

            st.warning(
                "MODERATE RISK — The model predicts an intermediate "
                "probability of serious delinquency."
            )

        else:

            st.error(
                "HIGH RISK — The model predicts an elevated "
                "probability of serious delinquency."
            )

        st.caption(
            "Risk categories use illustrative probability bands: "
            "below 10% (Low), 10–30% (Moderate), and 30% or above (High). "
            "These thresholds have not been validated for lending decisions."
        )



    
    # --------------------------------------------------
    # REPAYMENT HISTORY
    # --------------------------------------------------

    st.divider()

    with st.container(border=True):

        st.header("📋 Repayment History")

        st.caption(
            "Breakdown of the borrower's historical payment delays."
        )

        # Display delinquency metrics

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "30–59 Days Late",
                late_30_59
            )

        with col2:
            st.metric(
                "60–89 Days Late",
                late_60_89
            )

        with col3:
            st.metric(
                "90+ Days Late",
                late_90
            )

        with col4:
            st.metric(
                "Total Delinquencies",
                total_delinquency
            )

        st.divider()

        # Repayment history insights

        st.subheader("Repayment History Insights")

        if total_delinquency == 0:

            st.success(
                "No previous payment delinquencies were reported."
            )

        elif late_90 > 0:

            st.error(
                f"The borrower has {total_delinquency} recorded "
                f"past-due incidents, including {late_90} incidents "
                "of 90+ days late. This history indicates "
                "more prolonged repayment delays."
            )

        else:

            st.warning(
                f"The borrower has {total_delinquency} recorded "
                "past-due incidents. These payment delays may "
                "indicate potential repayment difficulties."
            )



# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CreditIQ | Educational Machine Learning Project | "
    "Predictions are experimental and should not be used "
    "for actual lending decisions."
)
