# 📦 Vendor Invoice Intelligence System

## **Freight Cost Prediction & Invoice Risk Flagging**

An end-to-end **Machine Learning application** designed to support
finance and procurement teams by predicting expected freight costs and
identifying vendor invoices that may require **manual approval**.

The project combines:

-   🗄️ SQL-based data extraction
-   🧹 Data preprocessing
-   📊 Exploratory Data Analysis (EDA)
-   🤖 Machine Learning
-   🔍 Model evaluation and hyperparameter tuning
-   💾 Model serialization with Joblib
-   🚀 Streamlit application development
-   🔮 Production-style inference modules

------------------------------------------------------------------------

## 📌 Table of Contents

-   [Project Overview](#project-overview)
-   [Business Problem](#business-problem)
-   [Business Objectives](#business-objectives)
-   [Solution Overview](#solution-overview)
-   [Key Features](#key-features)
-   [Data Sources](#data-sources)
-   [Data Preparation](#data-preparation)
-   [Exploratory Data Analysis](#exploratory-data-analysis)
-   [Feature Engineering](#feature-engineering)
-   [Machine Learning Models](#machine-learning-models)
-   [Invoice Risk Flagging Logic](#invoice-risk-flagging-logic)
-   [Model Evaluation](#model-evaluation)
-   [Hyperparameter Tuning](#hyperparameter-tuning)
-   [Application](#application)
-   [Project Structure](#project-structure)
-   [How the System Works](#how-the-system-works)
-   [Installation](#installation)
-   [How to Run the Project](#how-to-run-the-project)
-   [Inference](#inference)
-   [Example Predictions](#example-predictions)
-   [Business Impact](#business-impact)
-   [Limitations](#limitations)
-   [Future Improvements](#future-improvements)
-   [Author & Contact](#author--contact)

------------------------------------------------------------------------

## 📋 Project Overview

This project implements an **end-to-end machine learning system** for
vendor invoice intelligence.

The system performs two major tasks:

### 1. 🚚 Freight Cost Prediction (Regression)

Predicts the expected freight cost associated with a vendor invoice.

**Example inputs:**

-   Invoice quantity
-   Invoice dollars

The prediction can support:

-   Budgeting
-   Cost forecasting
-   Procurement planning
-   Vendor negotiations
-   Detection of unexpectedly high freight charges

### 2. 🚨 Invoice Risk Flagging (Classification)

Predicts whether an invoice should be sent for **manual
approval/review**.

The classification system learns from invoice and purchase-related
features and produces:

-   `0` → Invoice considered normal / suitable for automated processing
-   `1` → Invoice flagged for manual review

> **Important:** A flag indicates that an invoice requires additional
> review; it does not by itself prove fraud.

------------------------------------------------------------------------

## 🎯 Business Problem

Finance teams may process large numbers of vendor invoices. Manually
checking every invoice can be time-consuming and can allow unusual
transactions to pass through without sufficient review.

Potential warning signals include:

-   Invoice amount not matching the underlying purchase amount
-   Unusually high receiving delays
-   Unusual invoice quantities
-   Unusual freight costs
-   Differences between invoice-level and item-level totals

The goal of this project is to use machine learning to **prioritize
invoices that deserve human attention** while supporting automated
processing for lower-risk invoices.

------------------------------------------------------------------------

## 🎯 Business Objectives

The system is designed to:

1.  **Predict expected freight costs**
2.  **Identify potentially abnormal vendor invoices**
3.  **Reduce manual invoice-review workload**
4.  **Improve financial control**
5.  **Support faster finance operations**
6.  **Reduce potential financial leakage**
7.  **Provide a reusable ML inference pipeline**

------------------------------------------------------------------------

## 🏗️ Solution Overview

The overall workflow is:

``` text
SQLite Database
      │
      ▼
SQL Data Extraction
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Exploratory Data Analysis
      │
      ├───────────────────────┐
      ▼                       ▼
Freight Cost Prediction    Invoice Risk Flagging
      │                       │
      ▼                       ▼
Regression Model          Classification Model
      │                       │
      └──────────────┬────────┘
                     ▼
              Saved ML Models
                     │
                     ▼
               Inference Layer
                     │
                     ▼
             Streamlit Web App
```

------------------------------------------------------------------------

# 📊 Data Sources

The project uses a SQLite database containing purchase and
vendor-invoice information.

### Main tables

#### `purchases`

Contains purchase-order/item-level information such as:

-   `PONumber`
-   `Brand`
-   `Quantity`
-   `Dollars`
-   `PODate`
-   `ReceivingDate`

#### `vendor_invoice`

Contains vendor invoice information such as:

-   `PONumber`
-   `Quantity`
-   `Dollars`
-   `Freight`
-   `InvoiceDate`
-   `PODate`
-   `PayDate`

------------------------------------------------------------------------

# 🧹 Data Preparation

Purchase information is first aggregated at the purchase-order level.

Example SQL-derived features include:

``` text
total_brands
total_item_quantity
total_item_dollars
avg_receiving_delay
```

Invoice-level information is then joined with the purchase-level
aggregates using:

``` text
PONumber
```

The resulting dataset combines invoice information with the
corresponding purchase information.

------------------------------------------------------------------------

# 🔧 Feature Engineering

Several features are derived from the raw data.

### Purchase-level features

  -----------------------------------------------------------------------
  Feature                             Meaning
  ----------------------------------- -----------------------------------
  `total_brands`                      Number of unique brands in the PO

  `total_item_quantity`               Total purchased item quantity

  `total_item_dollars`                Total value of purchased items

  `avg_receiving_delay`               Average number of days between PO
                                      and receiving
  -----------------------------------------------------------------------

### Invoice-level features

  Feature                Meaning
  ---------------------- --------------------------------------------
  `invoice_quantity`     Quantity recorded on the invoice
  `invoice_dollars`      Dollar amount recorded on the invoice
  `Freight`              Freight amount
  `days_po_to_invoice`   Days between PO date and invoice date
  `days_to_pay`          Days between invoice date and payment date

------------------------------------------------------------------------

# 🚨 Invoice Risk Flagging Logic

The initial invoice-risk label is created using business rules.

An invoice is flagged when either of the following conditions is met:

### Rule 1 --- Invoice amount mismatch

``` python
abs(invoice_dollars - total_item_dollars) > 5
```

If the invoice amount differs from the aggregated item amount by more
than `$5`, the invoice is flagged.

### Rule 2 --- High receiving delay

``` python
avg_receiving_delay > 10
```

If the average receiving delay exceeds 10 days, the invoice is flagged.

### Final label

``` text
0 → Normal invoice
1 → Flagged invoice
```

These labels are subsequently used as the target variable for the
classification model.

------------------------------------------------------------------------

# 📈 Exploratory Data Analysis

EDA is performed to understand the dataset before model training.

Typical analysis includes:

### Distribution analysis

Understanding the distribution of:

-   Invoice quantities
-   Invoice dollars
-   Freight
-   Item quantities
-   Item dollars
-   Receiving delays

### Correlation analysis

Correlation matrices and heatmaps are used to identify relationships
between numerical variables.

### Flagged vs normal comparison

The dataset is divided into:

``` python
flagged = df_final[df_final["flag_invoice"] == 1]
normal = df_final[df_final["flag_invoice"] == 0]
```

This allows comparison of the characteristics of flagged and normal
invoices.

### Statistical testing

A two-sample Welch's t-test can be used to determine whether the mean of
a numerical metric differs significantly between flagged and normal
invoices.

A common significance threshold is:

``` text
p-value < 0.05
```

------------------------------------------------------------------------

# 🤖 Machine Learning Models

## Invoice Risk Classification

The project evaluates classification algorithms such as:

### Logistic Regression

Used as a baseline classification model.

It is useful for understanding whether the features have a relatively
simple linear relationship with the probability of an invoice being
flagged.

### Decision Tree Classifier

A tree-based model that learns decision rules from the input features.

### Random Forest Classifier

An ensemble of multiple decision trees.

Random Forest was selected as the final classification approach after
model comparison.

------------------------------------------------------------------------

# 🌲 Random Forest Hyperparameter Tuning

GridSearchCV is used to search for a better Random Forest configuration.

Parameters explored include:

``` python
n_estimators
max_depth
min_samples_split
min_samples_leaf
criterion
```

### `n_estimators`

Number of trees in the Random Forest.

Examples:

``` text
100
200
300
```

More trees can improve stability but increase training time.

### `max_depth`

Maximum depth of each decision tree.

``` text
None → no explicit maximum depth
4, 5, 6 → restrict tree depth
```

### `min_samples_split`

Minimum number of samples required to split an internal node.

### `min_samples_leaf`

Minimum number of samples required in a leaf node.

### `criterion`

Controls how the quality of a split is measured.

The project evaluates:

``` text
gini
entropy
```

------------------------------------------------------------------------

# 🎯 Model Selection Metric

The classification model is tuned using **F1-score**.

F1-score combines:

-   Precision
-   Recall

This is useful for invoice-risk detection because both false positives
and false negatives can matter.

The GridSearchCV configuration uses:

``` python
scoring = make_scorer(f1_score)
cv = 5
```

Therefore, the model is evaluated using **5-fold cross-validation**
during hyperparameter search.

------------------------------------------------------------------------

# 📊 Model Evaluation

Classification performance is evaluated using:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Classification report

Example:

``` text
              precision    recall    f1-score

Normal (0)
Flagged (1)
```

For risk detection, special attention should be given to **class 1
recall and F1-score**, not only overall accuracy.

> The Random Forest classifier achieved approximately **98% accuracy**
> in the project's reported evaluation.

Actual production performance should be validated on a truly unseen and
representative dataset.

------------------------------------------------------------------------

# 🚚 Freight Cost Prediction

The freight prediction module is a separate ML workflow.

The application accepts invoice information such as:

``` text
Quantity
Invoice Dollars
```

and sends the data to the trained freight-cost model.

The result is displayed as the predicted freight cost.

Conceptually:

``` text
Quantity + Invoice Dollars
            │
            ▼
      Trained Model
            │
            ▼
    Predicted Freight
```

------------------------------------------------------------------------

# 🖥️ Application

The project includes a Streamlit-based user interface called:

## 📦 Vendor Invoice Intelligence Portal

The interface provides two prediction modules.

### Module 1 --- Freight Cost Prediction

Users can enter:

-   Quantity
-   Invoice Dollars

and select:

**Predict Freight Cost**

The application returns the model's predicted freight cost.

### Module 2 --- Invoice Manual Approval Prediction

Users can enter:

-   Invoice Quantity
-   Freight
-   Invoice Dollars
-   Total Item Quantity
-   Total Item Dollars

and select:

**Evaluate Invoice Risk**

The model returns whether the invoice should be flagged for manual
approval.

------------------------------------------------------------------------

# 🧠 Application Decision Flow

``` text
User enters invoice information
            │
            ▼
      Streamlit UI
            │
            ▼
     Inference Function
            │
            ▼
     Saved ML Model
            │
            ▼
       Prediction
            │
       ┌────┴────┐
       ▼         ▼
     Flagged    Normal
       │         │
       ▼         ▼
Manual Review  Auto-Approval
```

------------------------------------------------------------------------

# 📁 Project Structure

Recommended structure:

``` text
Invoice_AI/
│
├── .venv/
│
├── Freight_Cost_Prediction/
│   ├── models/
│   │   └── predict_freight_model.pkl
│   │
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── Invoice_Flagging/
│   ├── models/
│   │   ├── scaler.pkl
│   │   └── predict_flag_invoice.pkl
│   │
│   ├── data_preprocessing.py
│   ├── modeling_evaluation.py
│   └── train.py
│
├── inferencing/
│   ├── predict_freight.py
│   └── predict_invoice_flagging.py
│
├── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

------------------------------------------------------------------------

# ⚙️ Installation

## 1. Clone or copy the project

Open the project directory in VS Code.

## 2. Create a virtual environment

``` bash
python -m venv .venv
```

## 3. Activate the environment

### Windows PowerShell

``` powershell
.venv\Scripts\Activate.ps1
```

If PowerShell execution policy prevents activation:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate:

``` powershell
.venv\Scripts\Activate.ps1
```

## 4. Install dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

# ▶️ How to Run the Project

## Step 1 --- Train the models

Train the freight-cost model using its training script:

``` bash
python Freight_Cost_Prediction/train.py
```

Train the invoice-risk model:

``` bash
python Invoice_Flagging/train.py
```

The trained models should be saved under their respective `models/`
directories.

------------------------------------------------------------------------

## Step 2 --- Test inference

Run the inference scripts individually.

For example:

``` bash
python inferencing/predict_freight.py
```

and:

``` bash
python inferencing/predict_invoice_flagging.py
```

------------------------------------------------------------------------

## Step 3 --- Launch Streamlit

From the project root:

``` bash
streamlit run app.py
```

Streamlit will provide a local URL, normally similar to:

``` text
http://localhost:8501
```

Open that URL in a browser.

------------------------------------------------------------------------

# 🔮 Inference Layer

The inference layer separates the trained models from the user
interface.

For example:

``` python
model = joblib.load(model_path)
prediction = model.predict(input_df)
```

This architecture provides a cleaner separation:

``` text
Training
   ↓
Model Artifact (.pkl)
   ↓
Inference Function
   ↓
Streamlit Application
```

This is closer to a production-style ML workflow than placing all
training code directly inside the application.

------------------------------------------------------------------------

# 💾 Model Serialization

The project uses **Joblib** to save trained models.

Example:

``` python
joblib.dump(model, "models/predict_flag_invoice.pkl")
```

The model can later be loaded using:

``` python
model = joblib.load("models/predict_flag_invoice.pkl")
```

The trained preprocessing scaler should also be saved when scaling is
part of the training pipeline:

``` python
joblib.dump(scaler, "models/scaler.pkl")
```

------------------------------------------------------------------------

# ⚠️ Important Production Considerations

The same preprocessing used during training must be applied during
inference.

For example:

``` text
Training:
Raw Features
     ↓
StandardScaler
     ↓
Random Forest

Inference:
New Features
     ↓
Same StandardScaler
     ↓
Random Forest
```

Do not fit a new scaler on the inference data.

Use:

``` python
scaler.transform(input_data)
```

rather than:

``` python
scaler.fit_transform(input_data)
```

during prediction.

------------------------------------------------------------------------

# 📌 Feature Consistency

The inference input must contain the same features used during model
training and in the same expected structure.

For the invoice-risk model, the feature set includes:

``` python
[
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]
```

Providing fewer or different features will result in a model input
error.

------------------------------------------------------------------------

# 📈 Business Impact

The proposed system can help organizations achieve:

### 📉 Improved cost forecasting

Freight costs can be estimated before or during invoice processing.

### 🚨 Reduced invoice risk

Potentially abnormal invoices can be prioritized for human review.

### ⚡ Faster finance operations

Finance teams do not need to manually inspect every invoice with the
same level of effort.

### 💰 Reduced financial leakage

Unexpected invoice amounts and abnormal patterns can receive additional
scrutiny.

### 🤝 Better vendor management

Historical prediction and anomaly information can support vendor
negotiations and performance analysis.

------------------------------------------------------------------------

# ⚠️ Limitations

This project is a machine-learning prototype and has several
limitations.

### 1. Rule-based labels

The initial invoice-risk target is generated using business rules rather
than confirmed fraud/manual-review outcomes.

Therefore:

``` text
flagged ≠ proven fraudulent
```

### 2. Potential data leakage

Features used to create the target should be carefully reviewed before
training.

If the target is directly derived from a feature, the model may learn
the rule rather than discover an independent pattern.

### 3. Accuracy alone is insufficient

A 98% accuracy score does not necessarily mean that the model is
suitable for production.

For risk classification, evaluate:

-   Recall
-   Precision
-   F1-score
-   Confusion matrix
-   False-negative rate
-   False-positive rate

### 4. Production validation

The model should be tested against future and representative production
data before deployment.

------------------------------------------------------------------------

# 🚀 Future Improvements

Potential improvements include:

## Data

-   Add historical vendor behavior
-   Add vendor-level risk scores
-   Add invoice frequency
-   Add PO/invoice quantity mismatch
-   Add freight-to-invoice ratio
-   Add historical payment behavior
-   Add seasonal patterns

## Machine Learning

-   Compare additional classifiers
-   Optimize classification threshold
-   Handle class imbalance
-   Perform feature importance analysis
-   Add SHAP explanations
-   Calibrate prediction probabilities
-   Track model drift

## Application

-   Add invoice upload functionality
-   Add CSV/Excel batch prediction
-   Add prediction probability
-   Add risk severity levels
-   Add model explanation
-   Add dashboard analytics
-   Add authentication
-   Add database logging

## MLOps

-   Add experiment tracking
-   Add model versioning
-   Add automated retraining
-   Add CI/CD
-   Add Docker deployment
-   Add API layer using FastAPI
-   Add monitoring and drift detection

------------------------------------------------------------------------

# 🧪 Suggested Production Architecture

A future production architecture could look like:

``` text
             ┌────────────────────┐
             │ Vendor Invoice DB  │
             └─────────┬──────────┘
                       │
                       ▼
              Data Processing
                       │
                       ▼
             Feature Engineering
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
       Freight Model       Risk Classifier
             │                   │
             └─────────┬─────────┘
                       ▼
                  Model API
                 (FastAPI)
                       │
                       ▼
                Streamlit UI
                       │
                       ▼
                Finance Team
```

------------------------------------------------------------------------

# 📚 Technologies Used

  Technology     Purpose
  -------------- ---------------------------------
  Python         Core programming language
  Pandas         Data manipulation
  NumPy          Numerical operations
  SQLite         Database
  SQL            Data extraction and aggregation
  Scikit-learn   Machine learning
  SciPy          Statistical testing
  Matplotlib     Visualization
  Seaborn        Statistical visualization
  Plotly         Interactive visualization
  Joblib         Model serialization
  Streamlit      Web application
  Git/GitHub     Version control

------------------------------------------------------------------------

# 👨‍💻 Author & Contact

**Author:** Shreejeet Tarale

This project was developed as an end-to-end Data Science / Machine
Learning portfolio project demonstrating:

-   SQL
-   Python
-   Data preprocessing
-   EDA
-   Statistical analysis
-   Classification
-   Regression
-   Hyperparameter tuning
-   Model evaluation
-   Model serialization
-   ML inference
-   Streamlit deployment

For professional or portfolio-related discussions, add your preferred
contact information here:

``` text
Email: <your-email>
LinkedIn: <your-linkedin>
GitHub: <your-github>
```

------------------------------------------------------------------------

# ⭐ Project Summary

**Vendor Invoice Intelligence System** demonstrates how a business
problem can be transformed into a complete machine-learning workflow:

``` text
Business Problem
      ↓
Data Extraction
      ↓
Data Cleaning
      ↓
EDA
      ↓
Feature Engineering
      ↓
Model Training
      ↓
Hyperparameter Tuning
      ↓
Model Evaluation
      ↓
Model Serialization
      ↓
Inference
      ↓
Streamlit Application
      ↓
Business Decision
```

The final objective is not simply to build a model, but to create a
**usable decision-support system for finance operations**.
