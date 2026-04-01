# 🚢 Titanic Survival Prediction: A Logistic Regression Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit_Learn-orange?style=for-the-badge&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Library-Pandas-150458?style=for-the-badge&logo=pandas)
![Accuracy](https://img.shields.io/badge/Accuracy-81%25-brightgreen?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

## 📌 Project Overview
This project applies a **Logistic Regression** machine learning model to the classic Titanic dataset to mathematically decode passenger survival rates. Rather than relying on historical anecdotes, this analysis quantifies the socio-economic and demographic factors that dictated the probability of survival during the 1912 disaster.

## 📊 Key Findings & Algorithmic Transparency
The model achieved a highly reliable predictive accuracy of **81.01%** on unseen test data. By extracting the mathematical weights (Feature Importance) from the algorithm, the following truths were confirmed:

* **The Primary Catalyst (Gender):** The `Sex` feature carried the heaviest mathematical weight. The algorithm independently verified that the "women and children first" protocol was strictly enforced.
* **The Primary Detriment (Socio-Economic Status):** The `Pclass` feature possessed the strongest negative correlation. Passengers relegated to 3rd Class faced disproportionately severe mathematical penalties to their survival odds.
* **Family Dynamics:** Feature engineering revealed that optimal survival conditions occurred within small family units (2–4 members), whereas solo travelers and massive families suffered the highest casualty rates.

## 🛠️ Technical Workflow & Methodology
1.  **Exploratory Data Analysis (EDA):** Visualizing complex distributions using `Seaborn` and `Matplotlib` (e.g., dual-overlapping histograms for age distribution).
2.  **Data Preprocessing:** * Imputing missing variables (Age, Embarked).
    * Encoding categorical variables into machine-readable formats.
    * Feature Engineering (aggregating `SibSp` and `Parch` into a unified `FamilySize` metric).
3.  **Model Training:** Implementing `LogisticRegression` from `sklearn.linear_model` with `StandardScaler` applied strictly post-split to prevent data leakage.
4.  **Advanced Evaluation:** Moving beyond basic accuracy by calculating the Confusion Matrix, Sensitivity (True Positive Rate), and Specificity (True Negative Rate).

## 🚀 How to Run the Project
To run this notebook locally and interact with the data:

1. Clone this repository to your local machine:
   ```bash
   git clone [https://github.com/Abhidalle/titanic-logistic-regression.git](https://github.com/Abhidalle/titanic-logistic-regression.git)
