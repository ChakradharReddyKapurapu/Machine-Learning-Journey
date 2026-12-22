
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

disease_df = pd.read_csv("Datasets/framingham.csv")

print(disease_df.head())
print("Dataset Shape:", disease_df.shape)
disease_df.info()
print(disease_df.isnull().sum())

disease_df.drop(columns=['education'], inplace=True)
disease_df.rename(columns={'male': 'Sex_male'}, inplace=True)
disease_df.dropna(axis=0, inplace=True)

print(disease_df.TenYearCHD.value_counts())

X = disease_df[
    ['age', 'Sex_male', 'cigsPerDay', 'totChol', 'sysBP', 'glucose']
]

y = disease_df['TenYearCHD']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=4
)

print('Train set:', X_train.shape, y_train.shape)
print('Test set:', X_test.shape, y_test.shape)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

plt.figure(figsize=(7, 5))
sns.countplot(x='TenYearCHD', data=disease_df, palette="BuGn_r")
plt.title("Heart Disease Distribution")
plt.show()

disease_df['TenYearCHD'].value_counts().plot(kind='bar')
plt.title("Heart Disease Cases")
plt.xlabel("TenYearCHD")
plt.ylabel("Count")
plt.show()

logreg = LogisticRegression()
logreg.fit(X_train, y_train)

y_pred = logreg.predict(X_test)

print('Accuracy of the model is =', accuracy_score(y_test, y_pred))

print('Classification Report:')
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

conf_matrix = pd.DataFrame(
    data=cm,
    columns=['Predicted: 0', 'Predicted: 1'],
    index=['Actual: 0', 'Actual: 1']
)

plt.figure(figsize=(8, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap="Greens")
plt.title("Confusion Matrix")
plt.show()

probabilities = logreg.predict_proba(X_test)

print("First 10 Prediction Probabilities:")
print(probabilities[:10])

print("Heart Disease Prediction Completed Successfully!")
