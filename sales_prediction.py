import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

import matplotlib.pyplot as plt
import seaborn as sns


# Load Cleaned Dataset

df = pd.read_csv('data/retail_sales_cleaned.csv')

print("Dataset Loaded Successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())


# Feature Selection

X = df.drop(['Order ID', 'Order Date', 'Sales Amount'], axis=1)

y = df['Sales Amount']

print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

print("\nFeature Selection Completed!")


# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTrain-Test Split Completed!")


# Linear Regression Model

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Training Completed!")


# Linear Regression Prediction

y_pred = model.predict(X_test)

print("\nActual Sales Amount:")
print(y_test.head(10).values)

print("\nPredicted Sales Amount:")
print(y_pred[:10])


# Linear Regression Evaluation

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nLinear Regression Evaluation Results:")

print("Mean Absolute Error:", mae)

print("Mean Squared Error:", mse)

print("Root Mean Squared Error:", rmse)

print("R2 Score:", r2)


# Actual vs Predicted Sales Graph

plt.figure(figsize=(10, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales Amount")

plt.ylabel("Predicted Sales Amount")

plt.title("Actual vs Predicted Sales - Linear Regression")

plt.tight_layout()

plt.show()

# Ridge Regression Hyperparameter Tuning

ridge_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge())
])

param_grid = {
    'ridge__alpha': [0.01, 0.1, 1, 10, 100, 1000]
}

grid_search = GridSearchCV(
    ridge_pipeline,
    param_grid,
    cv=5,
    scoring='r2'
)

grid_search.fit(X_train, y_train)

print("\nBest Alpha:", grid_search.best_params_)

print("Best Cross Validation R2:", grid_search.best_score_)


# Best Model Prediction

improved_ridge = grid_search.best_estimator_

improved_pred = improved_ridge.predict(X_test)


# Model Evaluation

improved_mae = mean_absolute_error(y_test, improved_pred)

improved_mse = mean_squared_error(y_test, improved_pred)

improved_rmse = np.sqrt(improved_mse)

improved_r2 = r2_score(y_test, improved_pred)

print("\nTuned Ridge Regression Results:")

print("MAE:", improved_mae)

print("MSE:", improved_mse)

print("RMSE:", improved_rmse)

print("R2 Score:", improved_r2)

# Random Forest Regression Model

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

print("\nRandom Forest Model Training Completed!")


# Prediction

rf_pred = rf_model.predict(X_test)


# Model Evaluation

rf_mae = mean_absolute_error(y_test, rf_pred)

rf_mse = mean_squared_error(y_test, rf_pred)

rf_rmse = np.sqrt(rf_mse)

rf_r2 = r2_score(y_test, rf_pred)


print("\nRandom Forest Regression Results:")

print("MAE:", rf_mae)

print("MSE:", rf_mse)

print("RMSE:", rf_rmse)

print("R2 Score:", rf_r2)

# Model Comparison

comparison = pd.DataFrame({
    'Model': [
        'Linear Regression',
        'Tuned Ridge Regression',
        'Random Forest'
    ],

    'MAE': [
        mae,
        improved_mae,
        rf_mae
    ],

    'RMSE': [
        rmse,
        improved_rmse,
        rf_rmse
    ],

    'R2 Score': [
        r2,
        improved_r2,
        rf_r2
    ]
})

print("\nModel Comparison Results:")

print(comparison)


# Model Comparison Graph

plt.figure(figsize=(10, 6))

plt.bar(comparison['Model'], comparison['R2 Score'])

plt.xlabel("Models")

plt.ylabel("R2 Score")

plt.title("Improved Model Performance Comparison")

plt.tight_layout()

plt.show()


print("\nSales Prediction Project Completed Successfully!")

# Feature Importance Analysis

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance Results:")
print(feature_importance)

# Feature Importance Graph

plt.figure(figsize=(12, 6))

sns.barplot(
    data=feature_importance,
    x='Importance',
    y='Feature'
)

plt.title('Feature Importance - Random Forest')
plt.tight_layout()

plt.show()

# Actual vs Predicted Sales - Ridge Regression

plt.figure(figsize=(10, 6))

plt.scatter(y_test, improved_pred)

plt.xlabel("Actual Sales Amount")

plt.ylabel("Predicted Sales Amount")

plt.title("Actual vs Predicted Sales - Tuned Ridge Regression")

plt.tight_layout()

os.makedirs("Graphs", exist_ok=True)


plt.savefig("Graphs/ridge_prediction_graph.png")

plt.show()

print("\nRidge Prediction Graph Saved Successfully!")




