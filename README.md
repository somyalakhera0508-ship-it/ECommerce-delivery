# ECommerce-delivery
Machine Learning project for predicting e-commerce delivery time and customer satisfaction using the Brazilian Olist dataset.
# Olist – E-Commerce Delivery and Customer Satisfaction Prediction

## Project Overview

This project focuses on analyzing e-commerce delivery performance and predicting customer satisfaction using the Brazilian E-Commerce Public Dataset by Olist.

The system uses Supervised Machine Learning to estimate delivery time and identify orders that are likely to receive poor customer reviews.

## Problem Statement

Late deliveries can negatively impact customer satisfaction and business performance. This project analyzes delivery patterns, customer reviews, seller performance, and product categories to understand the factors affecting delivery and customer experience.

## Project Objectives

1. Build a clean and integrated dataset from multiple Olist tables.
2. Predict the estimated delivery time of an order.
3. Identify orders at risk of receiving poor reviews (1 or 2 stars).
4. Analyze the relationship between delivery performance and customer satisfaction.
5. Identify problematic regions, sellers, and product categories.
6. Provide data-driven business recommendations.

## Machine Learning Tasks

### Target A – Delivery Time Prediction
- Problem Type: Regression
- Baseline: Linear Regression
- Other Models: Random Forest Regressor, Gradient Boosting Regressor
- Evaluation: MAE, RMSE, R² Score

### Target B – Poor Review Prediction
- Problem Type: Binary Classification
- Target: 1–2 star reviews
- Baseline: Logistic Regression
- Other Models: Random Forest Classifier, Gradient Boosting Classifier
- Evaluation: Precision, Recall, F1-Score, ROC-AUC and Accuracy

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Git and GitHub

## Dataset

Brazilian E-Commerce Public Dataset by Olist.

Dataset source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Download the dataset from Kaggle and place the extracted CSV files inside `dataset/raw/`.

The dataset is not included in this repository.

## Project Structure

```text
olist-delivery-satisfaction/
├── dataset/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
├── models/
├── visualizations/
├── reports/
├── app.py
├── requirements.txt
└── README.md
```

## Team Structure

This project is being developed collaboratively by a team of three members.

| Member | Responsibility |
|---|---|
| Member 1 | Data Cleaning, Integration and Feature Engineering |
| Member 2 | Delivery Time Prediction – Regression |
| Member 3 | Customer Satisfaction Prediction – Classification |

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/somyalakhera0508-ship-it/ECommerce-delivery
cd ECommerce-delivery
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and place the CSV files in `dataset/raw/`.

## Project Status

Currently in the initial development and repository setup phase.

Further updates, model results, visualizations and the working application will be added as development progresses.

## License and Dataset Usage

The dataset is provided by Olist under the CC BY-NC-SA 4.0 license. Refer to the original Kaggle dataset page for its terms of use.
