
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

housing = fetch_california_housing()

dataset = pd.DataFrame(housing.data, columns=housing.feature_names)
dataset['Price'] = housing.target

print(dataset.head())
print(dataset.tail())
dataset.info()
print(dataset.describe())
print(dataset.isnull().sum())
print(dataset.corr())

sns.pairplot(dataset)
plt.show()

fig, ax = plt.subplots(figsize=(15, 5))
sns.boxplot(data=dataset, ax=ax)
plt.show()

X = dataset.iloc[:, :-1]
y = dataset.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()

X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

X_train_norm = pd.DataFrame(X_train_norm, columns=X.columns)
X_test_norm = pd.DataFrame(X_test_norm, columns=X.columns)

fig, ax = plt.subplots(figsize=(15, 15))
sns.boxplot(data=X_train_norm, ax=ax)
plt.xticks(rotation=90)
plt.show()

fig, ax = plt.subplots(figsize=(15, 15))
sns.boxplot(data=X_test_norm, ax=ax)
plt.xticks(rotation=90)
plt.show()

regression = LinearRegression()
regression.fit(X_train_norm, y_train)

print("Coefficients:", regression.coef_)
print("Intercept:", regression.intercept_)

reg_pred = regression.predict(X_test_norm)

residuals = y_test - reg_pred

sns.displot(residuals, kind="kde")
plt.show()

print("Mean Squared Error:", mean_squared_error(y_test, reg_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, reg_pred))
print("R2 Score:", r2_score(y_test, reg_pred))

score = r2_score(y_test, reg_pred)

sample_data = pd.DataFrame(
    [[8.3252, 41, 6.9841, 1.0238, 322, 2.5555, 37.88, -122.23]],
    columns=X.columns
)

sample_data_scaled = scaler.transform(sample_data)
prediction = regression.predict(sample_data_scaled)

print("Predicted House Price:", prediction[0])
print("Predicted House Price in Dollars:", prediction[0] * 100000)

model_data = {
    "model": regression,
    "scaler": scaler,
    "features": list(X.columns)
}

with open("california_housing_model.pkl", "wb") as file:
    pickle.dump(model_data, file)

with open("california_housing_model.pkl", "rb") as file:
    loaded_data = pickle.load(file)

loaded_model = loaded_data["model"]
loaded_scaler = loaded_data["scaler"]

new_data = pd.DataFrame(
    [[8.3252, 41, 6.9841, 1.0238, 322, 2.5555, 37.88, -122.23]],
    columns=loaded_data["features"]
)

new_data_scaled = loaded_scaler.transform(new_data)
new_prediction = loaded_model.predict(new_data_scaled)

print("Loaded Model Prediction:", new_prediction[0])
