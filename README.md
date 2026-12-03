# CreditIQ -- Explainable Machine Learning for Credit Risk Assessment

CreditIQ is an end-to-end machine learning project focused on predicting the likelihood of serious borrower delinquency within the next two years.

The project uses historical financial and credit-behaviour data to develop a classification model capable of identifying patterns associated with borrower delinquency.

The development process covers exploratory data analysis, data cleaning, missing-value treatment, feature engineering, model development, evaluation and model explainability using SHAP.

An interactive Streamlit application demonstrates the trained model by allowing users to input borrower information and obtain risk predictions with explanations.

### Key Components

- Exploratory Data Analysis (EDA)
- Data Cleaning and Preprocessing
- Feature Engineering
- XGBoost Classification
- Model Evaluation
- SHAP-based Model Explainability
- Interactive Streamlit Dashboard

## Problem Statement

Financial institutions face the challenge of identifying borrowers who may become seriously delinquent on their financial obligations. Traditional credit assessment approaches often rely on predefined rules and historical credit indicators, which may not fully capture complex relationships between borrower characteristics and repayment behaviour.

CreditIQ approaches this problem as a supervised binary classification task.

Using historical borrower information, the objective is to predict whether an individual is likely to experience serious delinquency within the next two years.

The project aims to:

- Identify patterns associated with serious borrower delinquency.
- Analyse the relationship between financial characteristics and credit behaviour.
- Develop a machine learning model to estimate delinquency probability.
- Evaluate model performance, particularly its ability to identify high-risk borrowers.
- Interpret model predictions using SHAP to understand influential features.

**Prediction Target:** `SeriousDlqin2yrs`

- `0` — No serious delinquency within two years.
- `1` — Serious delinquency within two years.

CreditIQ is designed as a predictive decision-support prototype, not an automated loan approval system.

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset's structure, identify data quality issues, examine feature distributions and investigate relationships between borrower characteristics and serious delinquency.

The analysis focused on the following areas:

### 1. Target Variable Distribution
- Examined the distribution of the target variable `SeriousDlqin2yrs`.
- Identified a significant class imbalance between borrowers with and without serious delinquency.
- Observed that approximately 6.68% of observations belonged to the positive class.

### 2. Missing Value Analysis
- Investigated missing values across all features.
- Identified `MonthlyIncome` as having approximately 19.82% missing values.
- Identified `NumberOfDependents` as having approximately 2.62% missing values.

### 3. Feature Distribution Analysis
- Examined the distributions of numerical variables.
- Investigated skewness, outliers and unusual observations.
- Analysed borrower financial indicators such as income, debt ratio and revolving credit utilization.

### 4. Credit Behaviour Analysis
- Investigated delinquency-related variables.
- Examined the relationship between previous delinquency patterns and the target variable.
- Analysed how borrower financial characteristics varied across target classes.

### 5. Data Quality Investigation
- Identified unusual values, including age values of zero and special delinquency codes such as 96 and 98.
- Investigated these observations before deciding how to handle them during preprocessing.

EDA findings informed subsequent data cleaning, preprocessing and feature engineering decisions.

## Data Cleaning and Preprocessing

Data preprocessing was performed to address missing values, invalid observations and inconsistencies in the dataset before model development.

### 1. Removing Unnecessary Columns
- Removed the `Unnamed: 0` column because it represented an index rather than a meaningful predictive feature.

### 2. Handling Missing Values
- Identified missing values in `MonthlyIncome` and `NumberOfDependents`.
- Created missingness indicators: `IncomeMissing` and `DependentsMissing`.
- Used median imputation within the machine learning pipeline to handle missing numerical values.

### 3. Handling Invalid Age Values
- Identified observations where `age = 0`.
- Treated these values as missing and allowed the imputation pipeline to handle them.

### 4. Handling Special Delinquency Codes
- Investigated unusual values `96` and `98` in delinquency-related variables.
- Replaced these special codes with missing values.
- Created a `DelinquencyCodeAnomaly` indicator to retain information about these observations.

### 5. Train-Validation Split
- Split the training dataset into 80% training and 20% validation subsets.
- Used stratified sampling to preserve the target class distribution.
- Set `random_state=42` for reproducibility.

### 6. Feature Scaling
- Applied feature scaling for Logistic Regression.
- Kept scaling out of the XGBoost pipeline, as tree-based models do not require standard feature scaling.

Preprocessing operations were incorporated into machine learning pipelines where appropriate to maintain consistency between training and prediction.

## Feature Engineering

Feature engineering was performed to extract additional information from existing borrower credit-behaviour variables.

Three features were introduced to represent delinquency history and data anomalies.

### 1. TotalDelinquencyCount

Combined the borrower's delinquency counts across the three historical payment-delay categories:

- 30–59 days past due
- 60–89 days past due
- 90+ days past due

**Purpose:** To create an aggregate indicator of historical delinquency activity rather than relying exclusively on individual delinquency variables.

### 2. HasPreviousDelinquency

Created a binary feature indicating whether the borrower had any recorded delinquency activity.

- `1` — At least one recorded delinquency.
- `0` — No recorded delinquency.

**Purpose:** To distinguish borrowers with a history of payment delays from those without recorded delinquency.

### 3. DelinquencyCodeAnomaly

Created an indicator to identify observations containing special delinquency codes such as `96` and `98`, which were treated as missing values during preprocessing.

**Purpose:** To preserve information about unusual source-data codes instead of losing that information entirely during cleaning.

These engineered features were incorporated into the final Model B feature set to provide additional representations of borrower credit behaviour.

## Model Development

The project approached serious delinquency prediction as a supervised binary classification problem.

Multiple modelling approaches were explored to establish a baseline and investigate whether more complex algorithms could capture patterns in borrower financial and credit-behaviour data.

### 1. Logistic Regression — Baseline Model

Logistic Regression was used as a baseline classification algorithm.

It provides a relatively interpretable approach to binary classification and helps establish a reference point for evaluating more complex models.

Feature scaling was incorporated into its preprocessing pipeline.

### 2. XGBoost — Advanced Model

XGBoost (Extreme Gradient Boosting) was explored as a tree-based classification algorithm.

It was selected because gradient-boosted decision trees can capture nonlinear relationships and interactions between borrower characteristics.

Unlike Logistic Regression, XGBoost does not require standard feature scaling.

### 3. Model B — Final Candidate

Model B was developed using XGBoost with an engineered feature set containing:

- Original borrower financial and credit-behaviour variables.
- `TotalDelinquencyCount`
- `HasPreviousDelinquency`
- `DelinquencyCodeAnomaly`

The final feature set contained 13 features.

### 4. Preprocessing Pipeline

A Scikit-learn pipeline was used to integrate median imputation with the XGBoost classifier.

This ensured that missing numerical values were handled consistently during model training and prediction.

### 5. Model Selection

Model B was retained as the provisional final candidate based on its validation performance and its ability to identify delinquency patterns.

The model was saved as a serialized artifact using Joblib for integration with the Streamlit application.

## Model Evaluation

The final candidate model (Model B) was evaluated using a stratified validation set containing 20% of the original training data.

Since the dataset exhibits significant class imbalance, multiple evaluation metrics were considered rather than relying solely on accuracy.

### Validation Performance

| Metric | Score |
|---|---:|
| Accuracy | 93.79% |
| Precision | 61.07% |
| Recall | 19.40% |
| F1-score | 29.45% |
| ROC-AUC | 0.8704 |
| Average Precision | 0.4089 |
| Brier Score | 0.0485 |

### Evaluation Insights

- **Accuracy:** The model correctly classified approximately 93.79% of validation observations at the 0.5 threshold.
- **Precision:** Approximately 61.07% of predicted positive cases were actual positive cases.
- **Recall:** The model identified approximately 19.40% of actual serious-delinquency cases at the selected threshold.
- **F1-score:** Provides a balance between precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between positive and negative classes across classification thresholds.
- **Average Precision:** Evaluates precision-recall performance, particularly relevant for an imbalanced dataset.
- **Brier Score:** Measures the mean squared difference between predicted probabilities and actual binary outcomes.

### Key Observation

Although the model achieved high accuracy and a ROC-AUC of 0.8704, its recall at the 0.5 threshold was relatively low.

This highlights the importance of threshold selection in imbalanced classification problems, particularly when identifying high-risk borrowers is important.

The reported results are based on the validation dataset and should not be interpreted as unbiased estimates of performance on entirely unseen populations.

## Model Explainability — SHAP

To improve model interpretability, SHAP (SHapley Additive exPlanations) was used to examine the contribution of individual features to model predictions.

SHAP helps explain how different borrower characteristics influence the model's output.

### Global Feature Importance

The global SHAP analysis identified the following features among the most influential:

1. Revolving utilization of unsecured lines.
2. Number of times 30–59 days past due.
3. Number of times 90+ days past due.
4. Age.
5. Number of times 60–89 days past due.

### Individual Prediction Explanations

SHAP was also integrated into the Streamlit application to provide explanations for individual borrower predictions.

This allows users to examine which input features contributed positively or negatively to a model's output.

### Why SHAP?

- Improves transparency of model predictions.
- Helps identify influential borrower characteristics.
- Provides both global and individual-level explanations.
- Makes complex machine learning predictions easier to investigate.

**Important:** SHAP values represent contributions to the model output in log-odds space for this classifier. They do not represent direct percentage-point changes in predicted probability or establish causal relationships.

## Streamlit Application

An interactive web application was developed using Streamlit to demonstrate the trained CreditIQ model.

The application allows users to enter borrower financial and credit-behaviour information and obtain a serious delinquency risk prediction.

### Application Features

**1. Dashboard**
- Provides an overview of the CreditIQ project.
- Displays model status and available application features.

**2. Credit Assessment**
- Accepts borrower financial and credit-behaviour inputs.
- Generates a predicted serious delinquency probability.
- Displays the corresponding risk category.
- Presents a summary of the submitted borrower information.

**3. Model Insights**
- Displays information about the trained model.
- Explains model configuration and prediction methodology.
- Provides context about the model's capabilities and limitations.

**4. Model Explainability**
- Uses SHAP to visualize feature contributions.
- Helps users understand factors influencing individual predictions.

**5. About Project**
- Describes the problem statement, dataset, methodology and technologies used.

The application loads the previously trained model artifact using Joblib and performs predictions through the saved preprocessing and classification pipeline.

## Limitations

Despite demonstrating an end-to-end machine learning workflow, CreditIQ has several limitations.

- **Historical Data:** The model is trained on historical borrower data and may not fully reflect changing economic conditions or current lending environments.
- **Class Imbalance:** Serious-delinquency cases represent a relatively small proportion of the dataset, affecting the model's ability to identify positive cases.
- **Recall:** At the default classification threshold of 0.5, the model achieves a recall of approximately 19.40%, indicating that many actual positive cases are not identified.
- **Dataset Representation:** The training dataset may not represent all borrower populations, financial institutions or geographical regions.
- **Limited Financial Data:** The model relies on the features available in the dataset and does not incorporate live bank transactions, updated credit bureau records or real-time financial information.
- **Model Validation:** Validation results are based on a reused validation dataset and should not be treated as an unbiased estimate of real-world generalization.
- **Decision Support Only:** CreditIQ is an educational predictive prototype and is not intended to make actual lending or credit approval decisions.

These limitations highlight opportunities for further research, improved validation and more robust credit risk modelling.

## Future Work

CreditIQ Version 1 establishes an end-to-end machine learning workflow for predicting and explaining serious borrower delinquency. Several improvements and research directions could extend its capabilities in future versions.

### 1. What-If Risk Simulation

Develop an interactive simulation feature that allows users to modify hypothetical borrower financial characteristics and observe how the model's predicted delinquency probability changes.

Potential functionality:
- Adjust monthly income and debt ratio.
- Modify revolving credit utilization.
- Explore different hypothetical delinquency histories.
- Compare predictions across borrower scenarios.

**Objective:** Understand how changes in input characteristics influence model predictions. These simulations would demonstrate model sensitivity, not establish that changing a financial characteristic will causally reduce delinquency risk.

### 2. Financial Stress Analysis

Extend CreditIQ beyond a single risk probability by developing a financial stress analysis component.

Potential functionality:
- Identify borrower characteristics associated with financial stress.
- Analyse debt burden and credit utilization patterns.
- Examine historical delinquency indicators.
- Develop interpretable financial stress indicators.
- Investigate relationships between financial characteristics and predicted delinquency risk.

**Objective:** Provide a broader understanding of borrower financial conditions alongside the model's risk prediction.

### 3. Model Performance Improvements

- Investigate classification threshold optimization.
- Explore techniques for improving minority-class recall.
- Evaluate alternative machine learning algorithms.
- Conduct more robust validation using unseen data.
- Investigate probability calibration and model stability.

### 4. Fairness and Bias Analysis

Investigate whether model predictions and error rates differ across relevant borrower groups.

Potential research areas:
- Group-wise model performance.
- False-positive and false-negative disparities.
- Fairness evaluation across demographic groups where appropriate data is available.

### 5. Model Monitoring and Deployment

Explore more robust deployment capabilities, including:
- Prediction monitoring.
- Data drift detection.
- Model performance tracking.
- Periodic model evaluation and retraining.

These developments could transform CreditIQ from a standalone predictive assessment prototype into a more comprehensive and interpretable credit risk analytics platform.

## Technologies Used

The project was developed using the following tools and technologies.

### Programming Language
- Python

### Data Analysis and Manipulation
- Pandas
- NumPy

### Data Visualization
- Matplotlib
- Seaborn

### Machine Learning
- Scikit-learn
- XGBoost

### Model Explainability
- SHAP

### Application Development
- Streamlit

### Model Serialization
- Joblib

### Development Tools
- Jupyter Notebook
- Git
- GitHub

## Project Structure

```text
CreditIQ/
│
├── Data/
│   ├── cs-training.csv
│   └── cs-test.csv
│
├── Notebooks/
│   └── [Your EDA and model development notebooks]
│
├── Models/
│   └── creditiq_model.pkl
│
├── app.py
│
├── README.md
│
└── requirements.txt
```

## Installation and Usage

Follow these steps to run CreditIQ locally.

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd CreditIQ
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

### Requirements

- Python installed
- Required project dependencies
- Trained model artifact available at the expected path
- Project files arranged according to the repository structure

## Dataset

This project uses the **Give Me Some Credit** dataset from Kaggle.

The dataset contains historical borrower financial and credit-behaviour information and is used to predict serious delinquency within two years.

Dataset source: [Give Me Some Credit — Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit)

## Acknowledgements

- Kaggle for providing the Give Me Some Credit dataset.
- The open-source Python ecosystem and its contributors.
- The developers and maintainers of Scikit-learn, XGBoost, SHAP and Streamlit.