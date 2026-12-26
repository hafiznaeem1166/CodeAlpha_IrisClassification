# Iris Flower Classification

## Overview
A supervised machine learning classification project that predicts the species of Iris flowers (`setosa`, `versicolor`, `virginica`) based on sepal and petal measurements. Completed as part of my Data Science Internship at **CodeAlpha**.

## Tech Stack
- **Python 3.x**
- **Pandas** (Data structuring & inspection)
- **Scikit-Learn** (Dataset loading, Random Forest Classifier, model evaluation)
- **Matplotlib & Seaborn** (Pairplot & confusion matrix visualization)

## Project Workflow
1. Loaded the Iris dataset and mapped numeric target labels to species names.
2. Visualized feature distributions across species using a pairplot (`iris_pairplot.png`).
3. Split the dataset into training (80%) and testing (20%) sets with stratification.
4. Trained a `RandomForestClassifier` and evaluated performance using accuracy score, classification report, and confusion matrix (`confusion_matrix.png`).

## How to Run
```bash
pip install pandas scikit-learn matplotlib seaborn
python iris_classification.py
```
