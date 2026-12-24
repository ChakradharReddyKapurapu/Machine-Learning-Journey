from sklearn.datasets import load_iris  
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
import numpy as np

from sklearn import metrics
iris = load_iris() 

X = iris.data 
y = iris.target 
  
feature_names = iris.feature_names 
target_names = iris.target_names 
  
print("Feature names:", feature_names) 
print("Target names:", target_names) 

print("\nType of X is:", type(X)) 

print("\nFirst 5 rows of X:\n", X[:5])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=1)
print("\nShape of X_train:", X_train.shape)
print("Shape of X_test:", X_test.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of y_test:", y_test.shape)
categories_features=['cat','dog','dog','cat','bird']
encoder=LabelEncoder()
encoded_features=encoder.fit_transform(categories_features)
print("Encoded features:", encoded_features)

catregorical_features = np.array([['red'], ['green'], ['blue'], ['green'], ['red']])
onehot_encoder = OneHotEncoder(sparse_output=False)
onehot_encoded_features = onehot_encoder.fit_transform(catregorical_features)
print("One-hot encoded features:\n", onehot_encoded_features)   
log_reg=LogisticRegression(max_iter=200)
log_reg.fit(X_train,y_train)
y_pred = log_reg.predict(X_test)

print("Logistic Regression model accuracy:", metrics.accuracy_score(y_test, y_pred))