
# STEP 1: Importing Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing


# STEP 2: Loading Dataset

california_housing = fetch_california_housing()

X = pd.DataFrame(
    california_housing.data,
    columns=california_housing.feature_names
)

y = pd.Series(california_housing.target)


# STEP 3: Selecting Features

X = X[['MedInc', 'AveRooms']]


# STEP 4: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# STEP 5: Creating and Training Model

model = LinearRegression()

model.fit(X_train, y_train)


# STEP 6: Finding Intercept and Coefficients

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)


# STEP 7: Making Predictions

y_pred = model.predict(X_test)

print("\nFirst 5 Actual Values:")
print(y_test.head())

print("\nFirst 5 Predicted Values:")
print(y_pred[:5])


# STEP 8: Visualizing in 3D

fig = plt.figure(figsize=(10, 7))

ax = fig.add_subplot(111, projection='3d')

# Actual data points

ax.scatter(
    X_test['MedInc'],
    X_test['AveRooms'],
    y_test,
    color='blue',
    label='Actual Data'
)

# Generate values for the regression plane

x1_range = np.linspace(
    X_test['MedInc'].min(),
    X_test['MedInc'].max(),
    100
)

x2_range = np.linspace(
    X_test['AveRooms'].min(),
    X_test['AveRooms'].max(),
    100
)

x1, x2 = np.meshgrid(x1_range, x2_range)

# Predict house prices for the grid

grid_data = pd.DataFrame({
    'MedInc': x1.ravel(),
    'AveRooms': x2.ravel()
})

z = model.predict(grid_data).reshape(x1.shape)

# Draw regression plane

ax.plot_surface(
    x1,
    x2,
    z,
    color='red',
    alpha=0.5
)

# Labels and title

ax.set_xlabel('Median Income')
ax.set_ylabel('Average Rooms')
ax.set_zlabel('House Price')

ax.set_title('Multiple Linear Regression (3D)')

plt.legend()
plt.show()
