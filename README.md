# Bias-Audit-of-a-Hiring-Algorithm
Project Overview
This project focuses on identifying and reducing demographic bias in a loan approval classification model using IBM AI Fairness 360 (AIF360) and SHAP.

The objective is to evaluate fairness across demographic groups, apply bias mitigation techniques, and explain individual model predictions.

Objectives
Measure Demographic Parity and Equalized Odds.

Identify bias in loan approval decisions.

Apply Reweighing as a pre-processing technique.

Apply Equalized Odds Post-processing to reduce bias.

Use SHAP to explain individual predictions.

Identify proxy discrimination in model decisions.

Technologies Used
Python

Pandas

NumPy

Scikit-learn

IBM AI Fairness 360 (AIF360)

SHAP

Jupyter Notebook

Dataset
A synthetic dataset containing 10,000 records is generated for loan approval analysis.

Features include:

Income

Credit Score

Debt-to-Income Ratio

Years Employed

Number of Late Payments

Industry Sector

Gender (Protected Attribute)

Loan Approval (Target Variable)

Methodology
Generate a synthetic loan approval dataset.

Train a Logistic Regression classification model.

Evaluate fairness using demographic parity and equalized odds metrics.

Apply Reweighing to mitigate bias.

Apply Equalized Odds Post-processing.

Use SHAP for model interpretation and individual decision explanations.

Analyze proxy discrimination and compare results.

Bias Mitigation Techniques
Reweighing: Adjusts training sample weights to reduce demographic bias.

Equalized Odds Post-processing: Adjusts predictions to improve equality in error rates across demographic groups.

Results
The project compares fairness metrics before and after applying bias mitigation techniques.

It demonstrates the trade-off between demographic parity and equalized odds and highlights the importance of monitoring proxy features.

How to Run
Download or clone this repository.

Open the .ipynb file in Jupyter Notebook or Google Colab.

Install the required libraries.

Run all notebook cells sequentially.

Conclusion
This case study demonstrates how AI Fairness 360 and SHAP can help identify, measure, mitigate, and explain demographic bias in machine learning models.

It highlights the importance of building transparent, fair, and responsible AI systems.
