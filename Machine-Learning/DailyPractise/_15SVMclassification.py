
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("Datasets/WineQT.csv")

print(data.head())
print(data.info())

X = data.drop('quality', axis=1)
y = data['quality']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=44
)

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

svm_classifier = SVC()

svm_classifier.fit(X_train, y_train)

y_pred = svm_classifier.predict(X_test)

print("Default SVM Accuracy:", accuracy_score(y_test, y_pred))

param_grid = {
    'C': [0.1, 1, 10, 100],
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma': ['scale', 'auto'],
    'degree': [2, 3, 4]
}

grid_search = GridSearchCV(
    SVC(),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Grid Search Best Parameters:", grid_search.best_params_)
print("Grid Search Best Score:", grid_search.best_score_)

random_search = RandomizedSearchCV(
    SVC(),
    param_grid,
    cv=5,
    n_iter=20,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

print("Random Search Best Parameters:", random_search.best_params_)
print("Random Search Best Score:", random_search.best_score_)

svm_classifier_optimizedparams = SVC(
    **grid_search.best_params_
)

svm_classifier_optimizedparams.fit(X_train, y_train)

y_pred_optimized = svm_classifier_optimizedparams.predict(X_test)

print("Optimized SVM Accuracy:", accuracy_score(y_test, y_pred_optimized))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_optimized))

cm = confusion_matrix(y_test, y_pred_optimized)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted Quality")
plt.ylabel("Actual Quality")
plt.title("Wine Quality Prediction - SVM Confusion Matrix")

plt.show()
