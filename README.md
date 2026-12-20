# 🏦 Loan Approval Prediction — Supervised Machine Learning Comparison

An end-to-end Supervised Machine Learning project built for **learning and hands-on revision** of core classification algorithms, leak-free Scikit-Learn preprocessing pipelines, cross-validation, hyperparameter tuning, and overfitting analysis.

---

## 🎯 Project Purpose & Learning Outcomes
This repository was created as a structured hands-on revision project to master the complete tabular machine learning workflow:
* **Exploratory Data Analysis (EDA):** Identifying key financial drivers (`Credit_Score`, `DTI_Ratio`, `Applicant_Income`, `Savings`, and `Property_Area`).
* **Leak-Free Preprocessing:** Building modular `Pipeline` and `ColumnTransformer` workflows using `StandardScaler`, `OrdinalEncoder`, and `OneHotEncoder`.
* **Hyperparameter Tuning & Cross-Validation:** Applying `GridSearchCV` and `RandomizedSearchCV` across multiple model families.
* **Bias-Variance & Overfitting Control:** Diagnosing overfitting (`Train` vs. `Test` accuracy gaps) and regularizing tree depth and leaf splits.
* **Ensemble Learning:** Comparing Bagging, Boosting (`AdaBoost`, `Gradient Boosting`, `XGBoost`), and `StackingClassifier`.

---

## 📊 Dataset Overview
The dataset contains **1,000+ loan applications** with 17 applicant features and a binary target (`Loan_Approved`):
* **Numerical Features:** `Applicant_Income`, `Coapplicant_Income`, `Age`, `Credit_Score`, `Savings`, `Collateral_Value`, `Loan_Amount`, `Loan_Term`, `Dependents`, `Existing_Loans`, `DTI_Ratio`
* **Ordinal Features:** `Education_Level`, `Property_Area`
* **Nominal Features:** `Gender`, `Employment_Status`, `Loan_Purpose`, `Employer_Category`

---

## 🏆 Model Comparison Leaderboard (Test Set Results)

All models were evaluated on a 30% stratified test split (`300` samples: `211` Rejected, `89` Approved). **Regularized Random Forest** achieved the highest overall test accuracy (**92.33%**) while reducing the train-test overfit gap from `8.33%` down to `5.95%`.

| Rank | Model | Test Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **Random Forest (Regularized)** | **92.33%** | 80.77% | 94.38% | 87.05% |
| **2** | **Bagging (Decision Trees)** | **91.67%** | 79.63% | **96.63%** | **87.31%** |
| **3** | **XGBoost (Tuned)** | 91.33% | 79.44% | 95.51% | 86.73% |
| **4** | **Decision Tree (Tuned)** | 91.33% | **82.47%** | 89.89% | 86.02% |
| **5** | **Gradient Boosting (Tuned)** | 91.00% | 78.70% | 95.51% | 86.29% |
| **6** | **AdaBoost (Tuned)** | 90.67% | 78.50% | 94.38% | 85.71% |
| **7** | **Stacking (RF + GB + SVM)** | 90.33% | 79.00% | 92.13% | 85.05% |
| **8** | **SVM (Tuned)** | 88.67% | 80.22% | 82.02% | 81.11% |
| **9** | **Naive Bayes (`GaussianNB`)** | 85.00% | 75.58% | 73.03% | 74.29% |
| **10** | **Logistic Regression** | 84.33% | 73.86% | 73.03% | 73.45% |
| **11** | **K-Nearest Neighbors (KNN)** | 84.33% | 75.61% | 69.66% | 72.51% |

---

## 🛠️ Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn, XGBoost

---

## 🚀 How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/vishalkhade25/loan-approval-prediction-ml.git
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
3. Open and run the Jupyter Notebook (`loan_approval_ml.ipynb`).

---

## 👤 Author
**Vishal Khade**  
BTech Information Technology Student  
GitHub: [@vishalkhade25](https://github.com)
