
import numpy as np
import pandas as pd

from sklearn.naive_bayes import BernoulliNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("Datasets/spam_ham_dataset.csv")

print(df.shape)
print(df.columns)

df = df.drop(['Unnamed: 0'], axis=1)

X = df["text"].values
y = df["label_num"].values

cv = CountVectorizer(binary=True)

X = cv.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=0,
    stratify=y
)

bnb = BernoulliNB()

model = bnb.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))
