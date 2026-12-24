
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    'StudyHours': [1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 6, 7, 1, 5, 8, 4, 9, 10, 3, 6],
    'Attendance': [40, 45, 50, 55, 60, 65, 70, 80, 35, 48, 75, 85, 30, 62, 90, 58, 95, 98, 52, 72],
    'PreviousScore': [20, 25, 30, 40, 45, 55, 65, 75, 15, 35, 60, 80, 10, 50, 85, 42, 90, 95, 38, 68],
    'Result': [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

print(df.head())

X = df.drop('Result', axis=1)
y = df['Result']

xTrain, xTest, yTrain, yTest = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

base_model = DecisionTreeClassifier(max_depth=1, random_state=42)

model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

model.fit(xTrain, yTrain)

yPred = model.predict(xTest)
models = model.estimators_

print("Total models:", len(models))

for i, m in enumerate(models):
    print(f"Model {i+1}:")
    print(m)

for i, m in enumerate(model.estimators_):
    pred = m.predict(xTest)

    print(f"Model {i+1} Predictions:")
    print(pred)
        

print("Accuracy:", accuracy_score(yTest, yPred))

print("Confusion Matrix:")
print(confusion_matrix(yTest, yPred))

print("Classification Report:")
print(classification_report(yTest, yPred, zero_division=0))

new_student = pd.DataFrame(
    [[6, 75, 65]],
    columns=['StudyHours', 'Attendance', 'PreviousScore']
)

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Student will PASS")
else:
    print("Student may FAIL")
