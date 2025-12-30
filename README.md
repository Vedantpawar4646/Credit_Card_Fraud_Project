# 💳 Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Library](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

📊 Dataset (Kaggle Link)

👉 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Data:

Transactions made by European cardholders

0 = Normal, 1 = Fraud

Highly imbalanced (~0.17% fraud)


> **A Machine Learning project to detect fraudulent credit card transactions using SMOTE for class imbalance.**

---

## 📌 Problem Statement
Credit card fraud is a major financial problem, but it is hard to detect because it is very rare. In this dataset, only **0.17%** of transactions are fraud.

**Challenge:** Standard models (like basic Logistic Regression) will just predict "Legit" for everything and get 99.8% accuracy, but they will miss 100% of the fraud.
**Goal:** Build a model that prioritizes **Recall** (catching the fraud) even if it means slightly lower Precision.

---

## ⚙️ Workflow

1.  **Data Analysis:** Analyzed the class distribution (Normal vs Fraud).
2.  **Preprocessing:** * Scaled the `Amount` column using `StandardScaler`.
    * Dropped the `Time` column (not predictive).
3.  **Handling Imbalance:** Used **SMOTE (Synthetic Minority Over-sampling Technique)** to generate synthetic examples of fraud to train the model better.
4.  **Modeling:** Trained a **Logistic Regression** classifier on the balanced data.
5.  **Evaluation:** Used Confusion Matrix, Precision, Recall, and F1-Score.

---

## 📊 Results

| Metric | Score | Explanation |
| :--- | :--- | :--- |
| **Accuracy** | ~97% | *High, but misleading in imbalanced data.* |
| **Recall (Fraud)** | **~91%** | *Success! We caught 91% of fraud cases.* |
| **Precision (Fraud)** | ~6% | *Low. We flag some legit users as fraud, but this is a safer strategy for banks.* |

### 🧠 Business Insight
In fraud detection, **False Negatives** (missing a fraud) cost the bank money. **False Positives** (flagging a legit user) just cost a phone call. Therefore, this model is optimized for high Recall.

---

## 🚀 How to Run
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the notebook:
    ```bash
    jupyter notebook fraud_detection.ipynb
    ```

---


**Author:** [Vedant Pawar]
