# ChurnIQ – Customer Churn Prediction System

A Machine Learning project developed for **Devixo Solutions – Task 02** to analyze customer behaviour, identify churn patterns, and predict whether a customer is likely to leave a telecommunications service.

ChurnIQ provides an interactive Streamlit dashboard for dataset exploration, model training, evaluation, hyperparameter optimization, and customer-level predictions.

## Project Overview

Customer churn is a significant challenge for telecommunications companies. Identifying customers who are likely to discontinue their services can help businesses understand customer behaviour and improve retention strategies.

This project applies supervised machine learning techniques to historical customer data and compares multiple classification algorithms to predict customer churn.

## Project Objectives

- Analyze customer demographics, services, contracts, and billing information.
- Perform data cleaning and preprocessing.
- Explore customer churn patterns through visualizations.
- Train and compare multiple classification models.
- Optimize model performance using cross-validation.
- Evaluate models using standard classification metrics.
- Predict churn for individual customer profiles.

## Project Structure

```text
customer-churn-prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── best_churn_pipeline.joblib
│
└── reports/
    ├── figures/
    └── model_comparison.csv
```

*Note: The `src`, `models`, `notebooks`, and `reports` directories represent the suggested project organization. Keep only the files and folders included in your actual repository.*

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** Kaggle

[Download the Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The commonly distributed dataset contains 7,043 customer records and 21 columns.

It includes customer information related to:

- Demographics
- Internet and additional services
- Contract details
- Payment methods
- Monthly and total charges
- Customer tenure
- Churn status

### Data Preprocessing

The preprocessing workflow includes:

- Removing duplicate records.
- Excluding `customerID` from model training.
- Converting `TotalCharges` into numeric format.
- Handling missing values.
- Encoding categorical variables.
- Scaling numerical features.
- Separating features and the target variable.

The application automatically detects and loads the dataset from the project's `data/` directory. Manual dataset uploading is not required.

## Machine Learning Algorithms

Three classification algorithms are implemented:

| Algorithm | Description |
|---|---|
| Logistic Regression | A linear classification algorithm for predicting binary outcomes. |
| Decision Tree | A tree-based algorithm that learns decision rules from customer data. |
| Random Forest | An ensemble algorithm that combines multiple decision trees. |

## Hyperparameter Optimization

ChurnIQ includes two Scikit-learn hyperparameter optimization techniques:

- **GridSearchCV:** Evaluates specified parameter combinations using cross-validation.
- **RandomizedSearchCV:** Tests randomly selected parameter combinations to explore the search space efficiently.

These techniques help identify suitable model configurations and improve predictive performance.

## Application Features

| Module | Description |
|---|---|
| Overview | Displays dataset summaries and key customer statistics. |
| Dataset Explorer | Inspects records, columns, data types, and data quality. |
| Churn Insights | Visualizes churn distribution and customer behaviour. |
| Model Studio | Trains and compares classification algorithms. |
| Model Evaluation | Presents evaluation metrics and confusion matrices. |
| Hyperparameter Tuning | Optimizes models using GridSearchCV and RandomizedSearchCV. |
| Churn Prediction | Predicts churn for an individual customer profile. |
| Project Guide | Explains the workflow and application usage. |

## Visualizations

The dashboard uses interactive Plotly visualizations to present:

- Customer churn distribution.
- Customer service and contract patterns.
- Tenure and billing analysis.
- Model performance comparisons.
- Confusion matrices.
- Prediction probabilities.

## Model Evaluation

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall prediction correctness. |
| Precision | Measures how many predicted churn cases are correct. |
| Recall | Measures how many actual churn cases are identified. |
| F1-Score | Balances precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between classes. |
| Confusion Matrix | Summarizes correct and incorrect predictions. |
| Training Time | Measures model training duration. |

Actual model results should be generated through the application rather than assumed in advance.

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Plotly | Interactive visualizations |
| Joblib | Model serialization |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd customer-churn-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows – Command Prompt (CMD):**

```cmd
venv\Scripts\activate.bat
```

**Windows – PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Place the Dataset

Ensure the dataset is available at:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## VS Code Virtual Environment Issue and Solution

During project setup in Visual Studio Code, an activation issue occurred when using the integrated PowerShell terminal.

**Problem:**

PowerShell displayed a script execution error:

```text
Activate.ps1 cannot be loaded because running scripts
is disabled on this system.

PSSecurityException
```

This happened because the PowerShell execution policy restricted the execution of activation scripts.

**Solution Used:**

Instead of changing the system execution policy, the terminal was switched from PowerShell to **Command Prompt (CMD)**.

Follow these steps:

1. Open the project in Visual Studio Code.
2. Open the integrated terminal.
3. Click the terminal profile dropdown.
4. Select **Command Prompt (CMD)**.
5. Activate the virtual environment using:

```cmd
venv\Scripts\activate.bat
```

6. Install the required packages:

```cmd
pip install -r requirements.txt
```

7. Run the Streamlit application:

```cmd
streamlit run app.py
```

**Result:** The virtual environment was successfully activated through CMD, allowing the project dependencies to be installed and the application to run without modifying the PowerShell execution policy.

## Application Workflow

1. **Explore:** Review the dataset and customer information.
2. **Analyze:** Identify churn patterns through visualizations.
3. **Train:** Build classification models.
4. **Optimize:** Tune model parameters using cross-validation.
5. **Evaluate:** Compare model performance using evaluation metrics.
6. **Predict:** Enter customer information to estimate churn probability.

## Limitations

- Predictions are based on historical dataset patterns.
- Results may not generalize to every telecommunications company.
- Predictive relationships do not establish causal reasons for customer churn.
- Model predictions are estimates and should support, not replace, business decisions.

## Project References

1. [IBM Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
2. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
3. [Streamlit Documentation](https://docs.streamlit.io/)
4. [Plotly Python Documentation](https://plotly.com/python/)

## Author

**Dua Zehra**

Machine Learning and AI Developer

**Project:** Customer Churn Prediction System  
**Organization:** Devixo Solutions  
**Task:** Task 02 – Build and Compare Machine Learning Models

---

Developed to demonstrate how machine learning can transform customer data into actionable churn predictions.