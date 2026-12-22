
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

data = load_iris()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=99
)

clf = DecisionTreeClassifier(random_state=1)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Initial Model Accuracy:", accuracy)

param_grid = {
    'max_depth': range(1, 10),
    'min_samples_leaf': range(1, 20, 2),
    'min_samples_split': range(2, 20, 2),
    'criterion': ['entropy', 'gini']
}

tree = DecisionTreeClassifier(random_state=1)

grid_search = GridSearchCV(
    estimator=tree,
    param_grid=param_grid,
    cv=5,
    verbose=1,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Cross-Validation Accuracy:", grid_search.best_score_)
print("\nBest Parameters:")
print(grid_search.best_params_)

best_tree = grid_search.best_estimator_

y_pred_tuned = best_tree.predict(X_test)

tuned_accuracy = accuracy_score(y_test, y_pred_tuned)

print("\nTuned Model Accuracy:", tuned_accuracy)

plt.figure(figsize=(18, 12))

plot_tree(
    best_tree,
    filled=True,
    feature_names=data.feature_names,
    class_names=data.target_names,
    rounded=True
)

plt.title("Optimized Decision Tree Classifier")
plt.show()
