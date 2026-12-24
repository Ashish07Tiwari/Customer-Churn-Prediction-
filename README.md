# Customer Churn Prediction

An end-to-end **data science and machine learning project** that analyzes customer characteristics and usage behaviour to estimate the likelihood of customer churn. The project combines customer-level data, machine learning predictions, and **SHAP-based explainability** in an interactive Streamlit application.

The goal is not only to predict *whether* a customer may leave, but also to help understand **which customer attributes are influencing the prediction**. This makes the output more useful for customer-retention analysis and data-driven decision-making.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Project Objectives](#project-objectives)
- [Dataset and Features](#dataset-and-features)
- [Data Science Workflow](#data-science-workflow)
- [Machine Learning Approach](#machine-learning-approach)
- [Model Explainability with SHAP](#model-explainability-with-shap)
- [Application Screenshots](#application-screenshots)
- [Technology Stack](#technology-stack)
- [Run Locally](#run-locally)
- [How to Use the Application](#how-to-use-the-application)
- [Understanding the Prediction](#understanding-the-prediction)
- [Project Structure](#project-structure)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

Customer churn refers to a situation in which a customer stops using a company's product or service. Churn can affect recurring revenue, customer lifetime value, and the cost of acquiring new customers.

This project applies a supervised machine learning approach to customer data. A user enters customer details through a Streamlit interface, and the application returns a churn-risk prediction with a probability score. It also presents feature-level explanations using SHAP so that the prediction is easier to interpret.

### Key capabilities

- Customer-level churn prediction through an interactive web interface.
- Use of demographic, subscription, engagement, payment, and spending features.
- Churn probability display.
- Model confidence display as presented by the application.
- SHAP-based feature impact visualization.
- Identification of factors pushing the prediction towards or away from churn.
- Detailed explanations for individual feature contributions.

---

## Business Problem

Businesses often identify churn only after a customer has already stopped using their service. A predictive approach can help identify customers who may be at risk earlier.

The project addresses the following analytical question:

> Given a customer's profile, subscription details, usage behaviour, support history, and payment behaviour, how likely is that customer to churn?

A churn prediction can support further investigation and retention planning. For example, customers with low engagement or repeated support interactions may need a different retention strategy from customers whose subscription characteristics are the main contributors to their predicted risk.

The model output should be treated as a decision-support signal, not as a guarantee that a customer will leave.

---

## Project Objectives

1. Understand the customer attributes associated with churn.
2. Prepare customer data for machine learning.
3. Train and compare classification models.
4. Evaluate model performance on held-out data.
5. Generate churn predictions for individual customer records.
6. Explain model predictions using SHAP values.
7. Present predictions and explanations through a Streamlit application.

---

## Dataset and Features

The application accepts the following customer attributes:

| Feature | Description |
|---|---|
| `Age` | Customer's age. |
| `Gender` | Customer's gender category. |
| `Tenure` | Length of the customer's relationship with the service. |
| `Usage Frequency` | Frequency with which the customer uses the service. |
| `Support Calls` | Number of support calls made by the customer. |
| `Payment Delay` | Customer's payment delay measure. |
| `Subscription Type` | Customer's subscription category. |
| `Contract Length` | Duration/category of the customer's contract. |
| `Total Spend` | Total amount spent by the customer. |
| `Last Interaction` | Recency measure for the customer's last interaction. |
| `Churn` | Target variable indicating whether the customer churned. |

`Churn` is the target variable; the other columns are used as model input features. The exact encoding of the target and categorical variables should follow the preprocessing implemented in the training pipeline.

### Data preparation considerations

A reliable churn modelling workflow should check:

- Missing values and duplicate records.
- Data types and invalid values.
- Categorical feature encoding.
- Scaling requirements for algorithms sensitive to feature magnitude.
- Target distribution and possible class imbalance.
- Train/test separation to avoid data leakage.

Any preprocessing transformations used during training must also be applied consistently during prediction.

---

## Data Science Workflow

The project follows a typical supervised-learning workflow:

1. **Data understanding:** inspect the dataset, its columns, data types, and target variable.
2. **Data cleaning:** handle missing, duplicate, inconsistent, or invalid records where required.
3. **Exploratory Data Analysis (EDA):** investigate customer behaviour and relationships between input features and churn.
4. **Preprocessing:** prepare numerical and categorical variables for model training.
5. **Train/test split:** separate training data from held-out evaluation data.
6. **Model development:** train classification algorithms.
7. **Model evaluation and comparison:** compare candidate models using suitable classification metrics.
8. **Prediction pipeline:** apply the same preprocessing and trained model to new customer inputs.
9. **Explainability:** calculate SHAP values to interpret feature contributions.
10. **Application development:** expose the prediction workflow through Streamlit.

---

## Machine Learning Approach

This is a **supervised binary classification** problem: the model learns patterns from labelled customer records and predicts the churn class for a new customer.

The project explored multiple classification algorithms, including:

- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression
- XGBoost

The final model used by the application should be the model selected by the project's evaluation process. The model and its preprocessing objects should be loaded from the saved project artifacts rather than fitted again on individual user inputs.

### Model evaluation

For a churn classification task, useful evaluation metrics include:

| Metric | Why it matters |
|---|---|
| Accuracy | Overall proportion of correct predictions. |
| Precision | Of the customers predicted to churn, how many actually churned. |
| Recall | Of the customers who churned, how many the model identified. |
| F1-score | Harmonic mean of precision and recall. |
| ROC-AUC | Measures how well the model separates the two classes across thresholds. |
| Confusion Matrix | Shows true positives, true negatives, false positives, and false negatives. |

Accuracy alone may be misleading when churn and non-churn classes are imbalanced. Recall and precision are especially important because false negatives can cause at-risk customers to be missed, while false positives can lead to unnecessary retention outreach.

> **Note:** Add the final held-out test metrics here once you have confirmed the exact evaluation results from your training output. Do not report training scores as test performance.

---

## Model Explainability with SHAP

A prediction probability indicates the model's estimated risk, but it does not explain which input features influenced that result.

This project uses **SHAP (SHapley Additive exPlanations)** to interpret model predictions. SHAP assigns each feature a contribution value relative to the model's expected output.

### How to interpret the SHAP output

- **Positive SHAP value:** pushes the model output towards the churn class.
- **Negative SHAP value:** pushes the model output away from the churn class.
- **Larger absolute SHAP value:** indicates a larger contribution to the model output for the explained prediction.

The application displays:

- A feature-impact chart showing the top contributing features.
- A list of the strongest churn drivers.
- A list of factors reducing the predicted churn contribution.
- Detailed explanations for individual feature values and their SHAP contributions.

SHAP values explain the behaviour of the trained model. They do not establish that a feature causes a customer to churn.

---

## Application Screenshots

### 1. Customer Information Input

Enter customer information such as age, tenure, usage frequency, support calls, payment delay, subscription type, contract length, total spend, and last interaction.

![Customer information input form](screenshots/01-customer-input-form.webp)

### 2. Churn Prediction Result

After submitting the customer details, the application displays the predicted churn risk and probability.

![Customer churn prediction result](screenshots/02-prediction-result.webp)

### 3. Explainable AI — SHAP Feature Impact

The SHAP chart visualizes the contribution of the top features to the prediction. Positive and negative contributions indicate the direction in which a feature moves the model output.

![SHAP feature impact chart](screenshots/03-shap-feature-impact.webp)

### 4. Detailed SHAP Explanations

The detailed explanation section describes individual feature values and their corresponding SHAP contributions in a human-readable format.

![Detailed SHAP explanations](screenshots/04-shap-detailed-explanations.webp)

### 5. Detailed Explanations — Continued

Additional feature-level explanations help users inspect the factors that influenced the prediction.

![Additional SHAP explanations](screenshots/05-shap-detailed-explanations-continued.webp)

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Application | Streamlit |
| Visualization | Streamlit charts / plotting components |
| Development Tools | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## Run Locally

### Prerequisites

- Python installed on your system.
- Git installed.
- Access to this repository and its required model/data files.

### 1. Clone the repository

```bash
git clone https://github.com/Ashish07Tiwari/Customer-Churn-Prediction-.git
cd Customer-Churn-Prediction-
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

If dependencies are managed another way in the repository, follow that dependency file instead.

### 4. Start the Streamlit application

If the Streamlit entry-point file is `frontend.py`, run:

```bash
streamlit run frontend.py
```

If your entry-point has a different filename, replace `frontend.py` with the correct file.

Streamlit will provide a local URL in the terminal, usually:

```text
http://localhost:8501
```

---

## How to Use the Application

1. Start the Streamlit application.
2. Enter the customer's demographic and behavioural information.
3. Select the appropriate subscription and contract categories.
4. Click **Predict Customer Churn**.
5. Review the churn-risk message and probability.
6. Inspect the SHAP feature-impact chart.
7. Expand the detailed explanations to understand the contribution of individual features.

---

## Understanding the Prediction

The application presents two values:

- **Churn Probability:** the probability produced by the model for the churn class, displayed as a percentage.
- **Model Confidence:** the confidence value displayed by the application.

These values should not automatically be interpreted as interchangeable. A probability is a model output for a class; a confidence score depends on how the application defines and calculates it. Check the implementation before interpreting the two as separate calibrated measures.

The high-risk or low-risk label depends on the decision threshold configured in the application. Changing this threshold can change the predicted class even when the underlying probability remains the same.

---

## Project Structure

The README structure below follows the **actual top-level files and folders visible in this GitHub repository**:

```text
Customer-Churn-Prediction-/
│
├── Customer_Churn_Prediction.egg-info/
├── Notebook/
├── artifacts/
├── logs/
├── src/
├── app.py
├── frontend.py
├── requirement.txt
├── setup.py
└── README.md
```

### Main files and directories

| File / Directory | Purpose |
|---|---|
| `Notebook/` | Jupyter notebook(s) used for data analysis and experimentation. |
| `artifacts/` | Generated or saved project artifacts, such as trained model/preprocessing outputs. |
| `logs/` | Application or pipeline execution logs. |
| `src/` | Source package containing reusable project components and pipeline code. |
| `app.py` | Application-related entry point. |
| `frontend.py` | Streamlit frontend for customer churn prediction and SHAP explanations. |
| `requirement.txt` | Python package dependencies. |
| `setup.py` | Python package configuration. |
| `Customer_Churn_Prediction.egg-info/` | Package metadata generated during Python package installation/build. |

The repository's top-level structure is reproduced above. The contents inside `Notebook/`, `artifacts/`, `logs/`, and `src/` are not expanded here, so no internal filenames are assumed.

---

## Limitations and Responsible Use

- Predictions depend on the quality, representativeness, and recency of the training data.
- A model may perform differently on customers from a different business, time period, or population.
- SHAP explains model behaviour; it does not prove causal relationships.
- Probability estimates should be checked for calibration before being treated as real-world risk estimates.
- The model should be evaluated on independent data before being used in operational retention decisions.
- Customer data should be handled securely and in accordance with applicable privacy requirements.

This project is intended for learning, experimentation, and demonstration of a data science workflow. It should not be used as the sole basis for consequential decisions about individual customers.

---

## Future Improvements

- Add a detailed EDA report with churn distribution and feature-level analysis.
- Include a reproducible model-comparison report with cross-validation.
- Tune classification thresholds based on retention costs and business objectives.
- Calibrate predicted probabilities.
- Add SHAP summary and dependence plots for global model analysis.
- Add batch prediction for multiple customers.
- Track model performance and data drift over time.
- Add automated tests for preprocessing and prediction consistency.
- Deploy the application using a cloud platform.

---

## Author

**Ashish Tiwari**

- GitHub: [Ashish07Tiwari](https://github.com/Ashish07Tiwari)
- Project Repository: [Customer Churn Prediction](https://github.com/Ashish07Tiwari/Customer-Churn-Prediction-)

---

If you find this project useful, consider giving the repository a ⭐.
