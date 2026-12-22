
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

X, y = make_moons(n_samples=300, noise=0.25, random_state=42)

df = pd.DataFrame(X, columns=["Feature 1", "Feature 2"])
df["Target"] = y

print(df.head())
print("\nDataset Shape:", df.shape)

plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="black")
plt.title("Non-Linear Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

linear_model = SVC(kernel="linear", C=1.0)
linear_model.fit(X_train, y_train)

rbf_model = SVC(kernel="rbf", C=1.0, gamma="scale")
rbf_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)
rbf_pred = rbf_model.predict(X_test)

print("\nLinear SVM Accuracy:", accuracy_score(y_test, linear_pred))
print("RBF SVM Accuracy:", accuracy_score(y_test, rbf_pred))

print("\nRBF Classification Report:")
print(classification_report(y_test, rbf_pred))

def plot_decision_boundary(model, X, y, title):

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(7, 5))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="black")
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()

X_scaled = scaler.transform(X)

plot_decision_boundary(
    linear_model, X_scaled, y, "Linear SVM Decision Boundary"
)

plot_decision_boundary(
    rbf_model, X_scaled, y, "RBF SVM Decision Boundary"
)
