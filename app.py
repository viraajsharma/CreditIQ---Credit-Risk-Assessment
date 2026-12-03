from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
TRAINING_PATH = ROOT / "Data" / "cs-training.csv"
MODEL_PATH = ROOT / "Models" / "creditiq_model.pkl"
TARGET = "SeriousDlqin2yrs"
DELINQUENCY_FEATURES = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
ENGINEERED_FEATURES = {
    "TotalDelinquencyCount",
    "DelinquencyCodeAnomaly",
    "HasPreviousDelinquency",
}


st.set_page_config(
    page_title="CreditIQ | Credit risk analytics",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model_artifact() -> dict:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}")
    loaded = joblib.load(MODEL_PATH)
    required_keys = {"model", "features", "threshold"}
    missing_keys = required_keys.difference(loaded)
    if missing_keys:
        raise ValueError(
            "The saved model artifact is missing required keys: "
            + ", ".join(sorted(missing_keys))
        )
    return loaded


artifact = load_model_artifact()
model = artifact["model"]
FEATURES = list(artifact["features"])
threshold = float(artifact["threshold"])
classifier = model.named_steps["classifier"]
imputer = model.named_steps["imputer"]
RAW_FEATURES = [name for name in FEATURES if name not in ENGINEERED_FEATURES]


@st.cache_data
def load_training_data() -> pd.DataFrame:
    return pd.read_csv(TRAINING_PATH)


def engineer_features(raw_features: pd.DataFrame) -> pd.DataFrame:
    engineered = raw_features.copy()
    original_delinquency = engineered[DELINQUENCY_FEATURES].copy()
    engineered["DelinquencyCodeAnomaly"] = (
        original_delinquency.isin([96, 98]).any(axis=1).astype(int)
    )
    engineered = engineered.replace([np.inf, -np.inf], np.nan)
    engineered = engineered.astype(
        {column: "float64" for column in DELINQUENCY_FEATURES}
    )
    engineered.loc[:, DELINQUENCY_FEATURES] = engineered[
        DELINQUENCY_FEATURES
    ].replace([96, 98], np.nan)
    engineered["TotalDelinquencyCount"] = engineered[
        DELINQUENCY_FEATURES
    ].sum(axis=1, min_count=1)
    total_delinquency = engineered["TotalDelinquencyCount"]
    engineered["HasPreviousDelinquency"] = np.where(
        total_delinquency.isna(),
        np.nan,
        (total_delinquency > 0).astype(int),
    )
    return engineered.reindex(columns=FEATURES)


def borrower_features(values: dict) -> pd.DataFrame:
    raw_features = pd.DataFrame([values]).reindex(columns=RAW_FEATURES)
    return engineer_features(raw_features)


@st.cache_data(show_spinner="Evaluating the saved model on its holdout split…")
def evaluate_saved_model() -> dict:
    training = load_training_data()
    raw_features = training[RAW_FEATURES]
    target = training[TARGET]
    _, validation_raw, _, validation_target = train_test_split(
        raw_features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    validation_features = engineer_features(validation_raw)
    scores = model.predict_proba(validation_features)[:, 1]
    predictions = (scores >= threshold).astype(int)
    false_positive_rate, true_positive_rate, _ = roc_curve(
        validation_target, scores
    )
    return {
        "records": int(len(validation_target)),
        "accuracy": float(accuracy_score(validation_target, predictions)),
        "precision": float(
            precision_score(validation_target, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(validation_target, predictions, zero_division=0)
        ),
        "f1": float(f1_score(validation_target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(validation_target, scores)),
        "average_precision": float(
            average_precision_score(validation_target, scores)
        ),
        "confusion_matrix": confusion_matrix(
            validation_target, predictions, labels=[0, 1]
        ),
        "false_positive_rate": false_positive_rate,
        "true_positive_rate": true_positive_rate,
    }


@st.cache_resource
def load_shap_explainer():
    return shap.TreeExplainer(classifier)


def shap_attributions(features: pd.DataFrame) -> np.ndarray:
    transformed = imputer.transform(features[FEATURES])
    values = load_shap_explainer().shap_values(transformed)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values[0]


@st.cache_data(show_spinner="Calculating SHAP summaries…")
def global_shap_importance() -> pd.Series:
    training = load_training_data()
    raw_features = training[RAW_FEATURES]
    target = training[TARGET]
    _, validation_raw, _, _ = train_test_split(
        raw_features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    validation_features = engineer_features(validation_raw)
    sample = validation_features.sample(
        n=min(256, len(validation_features)), random_state=42
    )
    values = load_shap_explainer().shap_values(imputer.transform(sample[FEATURES]))
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return pd.Series(np.abs(values).mean(axis=0), index=FEATURES).sort_values()


FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Revolving utilization",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "30–59 days past due",
    "DebtRatio": "Debt ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open credit lines and loans",
    "NumberOfTimes90DaysLate": "90+ days past due",
    "NumberRealEstateLoansOrLines": "Real estate loans or lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "60–89 days past due",
    "NumberOfDependents": "Number of dependents",
    "TotalDelinquencyCount": "Total delinquency count",
    "DelinquencyCodeAnomaly": "Delinquency code anomaly",
    "HasPreviousDelinquency": "Previous delinquency",
}


def style_figure(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=12, t=16, b=12),
        font=dict(family="Inter, sans-serif", size=12, color="#475467"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    figure.update_xaxes(showgrid=True, gridcolor="#EAECF0", zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor="#EAECF0", zeroline=False)
    return figure


def show_plot(figure: go.Figure, *, key: str, alt: str) -> None:
    st.plotly_chart(
        figure,
        key=key,
        width="stretch",
        theme="streamlit",
        config={"displayModeBar": False},
        alt=alt,
    )


def risk_distribution_figure(counts: pd.Series) -> go.Figure:
    return style_figure(
        go.Figure(
            go.Pie(
                labels=["No serious delinquency", "Serious delinquency"],
                values=[int(counts.get(0, 0)), int(counts.get(1, 0))],
                hole=0.68,
                sort=False,
                marker=dict(colors=["#315A8A", "#D97706"]),
                textinfo="percent",
                textposition="inside",
                hovertemplate="%{label}<br>%{value:,} records (%{percent})<extra></extra>",
            )
        ),
        height=320,
    )


def feature_importance_figure() -> go.Figure:
    importance = pd.Series(classifier.feature_importances_, index=FEATURES)
    importance = importance.sort_values(ascending=True)
    return style_figure(
        go.Figure(
            go.Bar(
                x=importance.values,
                y=[FEATURE_LABELS.get(name, name) for name in importance.index],
                orientation="h",
                marker_color="#2563EB",
                hovertemplate="%{y}<br>Importance: %{x:.3f}<extra></extra>",
            )
        ),
        height=410,
    )


def roc_figure(metrics: dict) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=metrics["false_positive_rate"],
            y=metrics["true_positive_rate"],
            mode="lines",
            name=f"Saved model (AUC {metrics['roc_auc']:.3f})",
            line=dict(color="#2563EB", width=3),
            hovertemplate="False-positive rate: %{x:.3f}<br>True-positive rate: %{y:.3f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line=dict(color="#98A2B3", dash="dash"),
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        xaxis_title="False-positive rate",
        yaxis_title="True-positive rate",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return style_figure(figure, height=350)


def confusion_figure(matrix: np.ndarray) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Predicted no delinquency", "Predicted delinquency"],
            y=["Actual no delinquency", "Actual delinquency"],
            colorscale=[[0, "#EFF4FF"], [1, "#315A8A"]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Records: %{z:,}<extra></extra>",
        )
    )
    for row in range(2):
        for column in range(2):
            figure.add_annotation(
                x=column,
                y=row,
                text=f"{matrix[row, column]:,}",
                showarrow=False,
                font=dict(
                    color="#FFFFFF" if matrix[row, column] > matrix.max() * 0.6 else "#172B4D",
                    size=16,
                ),
            )
    figure.update_xaxes(title="Predicted label", side="bottom")
    figure.update_yaxes(title="Observed label", autorange="reversed")
    return style_figure(figure, height=350)


def header(eyebrow: str, title: str, description: str) -> None:
    st.caption(eyebrow.upper())
    st.title(title)
    st.write(description)


with st.sidebar:
    st.markdown("### CreditIQ")
    st.caption("Credit risk analytics")
    page = st.radio(
        "Workspace",
        ["Dashboard", "Credit Assessment", "Model Insights", "About Project"],
        key="nav",
        label_visibility="collapsed",
    )
    st.badge("Saved model loaded", icon=":material/check_circle:", color="green")
    st.caption("Research prototype · not for credit decisions")


if page == "Dashboard":
    header(
        "Credit risk intelligence · model monitoring",
        "Portfolio overview",
        "A view of the labeled credit-risk dataset and the saved model’s holdout performance.",
    )
    training = load_training_data()
    metrics = evaluate_saved_model()
    outcomes = training[TARGET].value_counts().reindex([0, 1], fill_value=0)
    delinquency_rate = float(outcomes.loc[1] / outcomes.sum())

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Training records", f"{len(training):,}", help="Rows in Data/cs-training.csv."
    )
    metric_columns[1].metric(
        "Default rate",
        f"{delinquency_rate:.2%}",
        help="Share of labeled records with SeriousDlqin2yrs = 1.",
    )
    metric_columns[2].metric(
        "Holdout ROC-AUC",
        f"{metrics['roc_auc']:.3f}",
        help="Saved model evaluated on the original stratified 20% holdout split.",
    )
    metric_columns[3].metric(
        "Holdout F1",
        f"{metrics['f1']:.3f}",
        help=f"At the saved model threshold of {threshold:g}.",
    )
    st.caption(
        f"Evaluation uses {metrics['records']:,} labeled holdout records; "
        "the saved model is evaluated as-is and is not retrained."
    )

    left, right = st.columns([0.9, 1.1])
    with left:
        with st.container(border=True):
            st.subheader("Observed outcomes")
            st.caption("Training labels, not model-generated risk bands.")
            show_plot(
                risk_distribution_figure(outcomes),
                key="dashboard-outcomes",
                alt="Training labels show the share of records with and without serious delinquency.",
            )
    with right:
        with st.container(border=True):
            st.subheader("Delinquency by age")
            st.caption("Observed serious-delinquency rate across age ranges.")
            age_bands = pd.cut(
                training["age"],
                bins=[0, 24, 34, 44, 54, 64, np.inf],
                labels=["0–24", "25–34", "35–44", "45–54", "55–64", "65+"],
                include_lowest=True,
            )
            rate_by_age = (
                training.assign(age_band=age_bands)
                .groupby("age_band", observed=False)[TARGET]
                .mean()
                .dropna()
                .rename("Observed rate")
                .reset_index()
            )
            age_figure = go.Figure(
                go.Bar(
                    x=rate_by_age["age_band"].astype(str),
                    y=rate_by_age["Observed rate"],
                    marker_color="#2563EB",
                    hovertemplate="%{x}<br>Observed rate: %{y:.2%}<extra></extra>",
                )
            )
            age_figure.update_layout(yaxis_title="Observed delinquency rate")
            age_figure.update_yaxes(tickformat=".0%")
            show_plot(
                style_figure(age_figure, height=320),
                key="dashboard-age-risk",
                alt="Observed serious-delinquency rates across borrower age bands.",
            )

    with st.container(border=True):
        st.subheader("Model snapshot")
        snapshot_col, action_col = st.columns([3, 1], vertical_alignment="center")
        snapshot_col.write(
            "The saved artifact is the engineered-feature XGBoost pipeline. "
            "Assessment scores use the threshold stored with that artifact."
        )
        action_col.button(
            "Assess borrower",
            width="stretch",
            on_click=lambda: st.session_state.update({"nav": "Credit Assessment"}),
        )


elif page == "Credit Assessment":
    header(
        "Borrower analysis",
        "Credit assessment",
        "Estimate a borrower’s serious-delinquency score over the next two years.",
    )
    st.warning(
        "Educational prototype only. This score is not a lending, credit-approval, "
        "or financial decision.",
        icon=":material/warning:",
    )

    with st.form("credit_assessment"):
        with st.container(border=True):
            st.subheader("Borrower profile")
            st.caption("Demographic and income information.")
            age_col, income_col, dependent_col = st.columns(3)
            age = age_col.number_input("Age", min_value=18, max_value=100, value=30)
            monthly_income = income_col.number_input(
                "Monthly income",
                min_value=0.0,
                max_value=10_000_000.0,
                value=5_000.0,
                help="Enter the reported monthly income, or mark it unavailable below.",
            )
            dependents = dependent_col.number_input(
                "Number of dependents", min_value=0, value=0
            )

        with st.container(border=True):
            st.subheader("Credit behavior")
            st.caption("Revolving utilization and repayment history.")
            utilization_col, late_30_col = st.columns(2)
            revolving_utilization = utilization_col.number_input(
                "Revolving utilization",
                min_value=0.0,
                max_value=100_000.0,
                value=0.0,
                help="Ratio of revolving credit used to available credit; values may exceed 1.",
            )
            late_30_59 = late_30_col.number_input(
                "Times 30–59 days past due", min_value=0, value=0
            )
            late_60_col, late_90_col = st.columns(2)
            late_60_89 = late_60_col.number_input(
                "Times 60–89 days past due", min_value=0, value=0
            )
            late_90 = late_90_col.number_input(
                "Times 90+ days past due", min_value=0, value=0
            )

        with st.container(border=True):
            st.subheader("Financial obligations")
            st.caption("Debt burden and current credit lines.")
            debt_col, open_lines_col, real_estate_col = st.columns(3)
            debt_ratio = debt_col.number_input(
                "Debt ratio", min_value=0.0, max_value=1_000_000.0, value=0.0
            )
            open_credit_lines = open_lines_col.number_input(
                "Open credit lines and loans", min_value=0, value=5
            )
            real_estate_loans = real_estate_col.number_input(
                "Real estate loans or lines", min_value=0, value=0
            )

        with st.container(border=True):
            st.subheader("Unavailable information")
            st.caption(
                "Selected values are passed as missing and handled by the saved "
                "pipeline’s median imputer."
            )
            missing_income_col, missing_dependents_col = st.columns(2)
            income_missing = missing_income_col.checkbox(
                "Monthly income is unavailable"
            )
            dependents_missing = missing_dependents_col.checkbox(
                "Number of dependents is unavailable"
            )

        submitted = st.form_submit_button(
            "Run assessment", type="primary", width="stretch"
        )

    if submitted:
        input_values = {
            "RevolvingUtilizationOfUnsecuredLines": revolving_utilization,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio,
            "MonthlyIncome": np.nan if income_missing else monthly_income,
            "NumberOfOpenCreditLinesAndLoans": open_credit_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate_loans,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": np.nan if dependents_missing else dependents,
        }
        input_features = borrower_features(input_values)
        score = float(model.predict_proba(input_features)[:, 1][0])
        at_or_above_threshold = score >= threshold
        attributions = pd.Series(
            shap_attributions(input_features), index=FEATURES
        ).sort_values(key=np.abs, ascending=True)

        st.space("medium")
        score_col, explanation_col = st.columns([0.8, 1.2])
        with score_col:
            with st.container(border=True):
                st.subheader("Assessment result")
                st.metric(
                    "Model score",
                    f"{score:.1%}",
                    help=(
                        "The saved classifier’s positive-class output. It is an "
                        "estimated score, not a guarantee of calibrated probability."
                    ),
                )
                st.progress(
                    score,
                    text=f"Saved classification threshold: {threshold:.2f}",
                )
                if at_or_above_threshold:
                    st.error("At or above the saved model threshold")
                else:
                    st.success("Below the saved model threshold")
                st.caption(
                    "The stored threshold is a classification cutoff, not a "
                    "recommended lending policy."
                )
        with explanation_col:
            with st.container(border=True):
                st.subheader("Score explanation")
                st.caption(
                    "SHAP contributions on the model-output scale; positive values "
                    "raise the score and negative values lower it."
                )
                top_attributions = attributions.tail(10)
                shap_figure = go.Figure(
                    go.Bar(
                        x=top_attributions.values,
                        y=[
                            FEATURE_LABELS.get(name, name)
                            for name in top_attributions.index
                        ],
                        orientation="h",
                        marker_color=[
                            "#DC2626" if value > 0 else "#2563EB"
                            for value in top_attributions.values
                        ],
                        hovertemplate="%{y}<br>SHAP contribution: %{x:.4f}<extra></extra>",
                    )
                )
                shap_figure.update_layout(
                    xaxis_title="SHAP contribution",
                    yaxis_title=None,
                )
                show_plot(
                    style_figure(shap_figure, height=390),
                    key="assessment-shap",
                    alt="The strongest borrower-specific SHAP contributions, showing which features raise or lower the model score.",
                )


elif page == "Model Insights":
    header(
        "Model monitoring",
        "Model insights",
        "Evaluation of the saved classifier on the notebook’s stratified validation split.",
    )
    metrics = evaluate_saved_model()
    st.caption(
        f"{metrics['records']:,} validation records · saved threshold {threshold:g} · "
        "no retraining performed"
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    metric_columns[1].metric("Precision", f"{metrics['precision']:.3f}")
    metric_columns[2].metric("Recall", f"{metrics['recall']:.3f}")
    metric_columns[3].metric("F1-score", f"{metrics['f1']:.3f}")
    st.caption(
        f"Average precision: {metrics['average_precision']:.3f} · "
        f"accuracy: {metrics['accuracy']:.3f}. Precision, recall, F1, and "
        "accuracy use the artifact’s stored threshold."
    )

    roc_col, matrix_col = st.columns(2)
    with roc_col:
        with st.container(border=True):
            st.subheader("Discrimination")
            st.caption("The ROC curve is evaluated across classification thresholds.")
            show_plot(
                roc_figure(metrics),
                key="insights-roc",
                alt=f"Holdout ROC curve for the saved model with ROC-AUC {metrics['roc_auc']:.3f}.",
            )
    with matrix_col:
        with st.container(border=True):
            st.subheader("Confusion matrix")
            st.caption(f"Observed versus predicted labels at threshold {threshold:g}.")
            show_plot(
                confusion_figure(metrics["confusion_matrix"]),
                key="insights-confusion",
                alt="Holdout confusion matrix showing observed and predicted delinquency counts.",
            )

    importance_col, shap_col = st.columns(2)
    with importance_col:
        with st.container(border=True):
            st.subheader("Feature importance")
            st.caption("Split-based importance from the saved XGBoost classifier.")
            show_plot(
                feature_importance_figure(),
                key="insights-feature-importance",
                alt="Saved classifier feature importances, ranked from least to most influential.",
            )
    with shap_col:
        with st.container(border=True):
            st.subheader("Global SHAP summary")
            st.caption(
                "Mean absolute contribution over a deterministic sample of up to "
                "256 holdout records."
            )
            global_importance = global_shap_importance()
            shap_global_figure = go.Figure(
                go.Bar(
                    x=global_importance.values,
                    y=[
                        FEATURE_LABELS.get(name, name)
                        for name in global_importance.index
                    ],
                    orientation="h",
                    marker_color="#2A7F87",
                    hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
                )
            )
            shap_global_figure.update_layout(
                xaxis_title="Mean absolute SHAP value",
                yaxis_title=None,
            )
            show_plot(
                style_figure(shap_global_figure, height=410),
                key="insights-global-shap",
                alt="Mean absolute SHAP contributions across a sample of holdout borrowers, ranked by feature.",
            )


else:
    header(
        "Project documentation",
        "About CreditIQ",
        "A transparent walkthrough of the data, saved model, and intended use.",
    )
    st.warning(
        "This is an educational research prototype. It is not validated for "
        "underwriting, credit eligibility, or other consequential decisions.",
        icon=":material/info:",
    )

    overview_col, dataset_col = st.columns(2)
    with overview_col:
        with st.container(border=True):
            st.subheader("Project overview")
            st.write(
                "CreditIQ estimates the historical target `SeriousDlqin2yrs`: "
                "whether a borrower experienced serious delinquency within two "
                "years. The app loads the existing serialized pipeline and never "
                "fits or replaces the model."
            )
    with dataset_col:
        with st.container(border=True):
            st.subheader("Dataset")
            st.write(
                "The labeled training file contains 150,000 records and ten raw "
                "borrower features, plus an identifier and target. Monthly income "
                "and number of dependents contain missing values. The supplied "
                "test file has no target labels, so it is not used to report "
                "evaluation metrics."
            )

    methodology_col, engineering_col = st.columns(2)
    with methodology_col:
        with st.container(border=True):
            st.subheader("Methodology and model selection")
            st.write(
                "The saved artifact is an XGBoost binary classifier wrapped in a "
                "median-imputation pipeline. The project notebook compares the "
                "original feature set with an engineered variant and saves the "
                "engineered model. Evaluation uses the original stratified "
                "80/20 split (random state 42); the app reports predictions from "
                "that saved model without retraining."
            )
            st.write(
                f"The decision cutoff is read from the artifact ({threshold:g}); "
                "it is not tuned or changed by the interface."
            )
    with engineering_col:
        with st.container(border=True):
            st.subheader("Feature engineering")
            st.write(
                "Three features are derived in the same order and form used by "
                "the saved artifact: total delinquency count, a flag for source "
                "codes 96/98, and a flag for any prior delinquency. Codes 96/98 "
                "are treated as missing in the three delinquency-count fields; "
                "the original pipeline imputes missing feature values with "
                "training medians."
            )

    with st.container(border=True):
        st.subheader("Limitations")
        st.markdown(
            """
            - The data is historical and may not represent current applicants or lending conditions.
            - The holdout results are internal validation results, not independent external validation.
            - The score is not presented as calibrated; SHAP explains model contributions, not causation.
            - Fairness, drift, and operational monitoring have not been established by this prototype.
            - Do not use the output as the sole basis for a credit, lending, or financial decision.
            """
        )
