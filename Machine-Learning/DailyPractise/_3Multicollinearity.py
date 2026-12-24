import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
data=pd.read_csv("Datasets/BMI.csv")


data['Gender'] = data['Gender'].map({'Male':0, 'Female':1})

X = data[['Gender', 'Height', 'Weight']]

vif_data = pd.DataFrame()
vif_data["feature"] = X.columns

vif_data["VIF"] = [variance_inflation_factor(X.values, i)
                          for i in range(len(X.columns))]
print(vif_data)
