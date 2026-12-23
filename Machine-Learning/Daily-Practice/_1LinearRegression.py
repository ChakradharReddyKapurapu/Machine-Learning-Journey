
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Generate random dataset
np.random.seed(42)

X = np.random.rand(50, 1) * 100

Y = 3.5 * X + np.random.randn(50, 1) * 20

# 2. Create and train the model
model = LinearRegression()

model.fit(X, Y)

# 3. Predict Y values
Y_pred = model.predict(X)

# 4. Visualize the regression line
indices = np.argsort(X[:, 0])

plt.figure(figsize=(8, 6))

plt.scatter(X, Y, color='blue', label='Data Points')

plt.plot(
    X[indices],
    Y_pred[indices],
    color='red',
    linewidth=2,
    label='Regression Line'
)

plt.title('Linear Regression on Random Dataset')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)

plt.show()

# 5. Print slope and intercept
print("Slope:", model.coef_[0][0])
print("Intercept:", model.intercept_[0])
