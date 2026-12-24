
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = fetch_california_housing(as_frame=True)


df = data.frame

print(df.head())
print(df.info())

X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=44
)

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

svr_model = SVR()

svr_model.fit(X_train, y_train)

y_pred = svr_model.predict(X_test)

print("\nDefault SVR Performance")

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

param_grid = {
    'C': [0.1, 1, 10, 100],
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma': ['scale', 'auto'],
    'epsilon': [0.01, 0.1, 0.2, 0.5],
    'degree': [2, 3, 4]
}

grid_search = GridSearchCV(
    SVR(),
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nGrid Search Best Parameters:", grid_search.best_params_)
print("Grid Search Best Score:", grid_search.best_score_)

random_search = RandomizedSearchCV(
    SVR(),
    param_grid,
    cv=5,
    n_iter=20,
    scoring='r2',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

print("\nRandom Search Best Parameters:", random_search.best_params_)
print("Random Search Best Score:", random_search.best_score_)

svr_optimized = SVR(**grid_search.best_params_)

svr_optimized.fit(X_train, y_train)

y_pred_optimized = svr_optimized.predict(X_test)

print("\nOptimized SVR Performance")

print("MAE:", mean_absolute_error(y_test, y_pred_optimized))
print("MSE:", mean_squared_error(y_test, y_pred_optimized))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_optimized)))
print("R2 Score:", r2_score(y_test, y_pred_optimized))

print("\nModel Performance Comparison")

print("Default SVR R2 Score:", r2_score(y_test, y_pred))
print("Optimized SVR R2 Score:", r2_score(y_test, y_pred_optimized))

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred_optimized, alpha=0.5)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()

plt.figure(figsize=(8, 6))

residuals = y_test - y_pred_optimized

sns.histplot(residuals, kde=True)

plt.xlabel("Prediction Errors")
plt.title("SVR Residual Distribution")

plt.show()
