
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

import warnings
warnings.filterwarnings('ignore')


# 1. Load Dataset

df = pd.read_csv('Datasets/boxoffice.csv', encoding='latin-1')

print(df.head())
print(df.shape)
df.info()
print(df.describe().T)


# 2. Drop Unnecessary Columns

to_remove = ['world_revenue', 'opening_revenue', 'budget']

df.drop(columns=to_remove, inplace=True, errors='ignore')


# 3. Handle Missing Values

for col in ['MPAA', 'genres']:
    df[col] = df[col].fillna(df[col].mode()[0])

df.dropna(inplace=True)

print("Missing Values:", df.isnull().sum().sum())


# 4. Convert Numerical Columns

for col in ['domestic_revenue', 'opening_theaters', 'release_days']:

    df[col] = (
        df[col]
        .astype(str)
        .str.replace(r'[$,]', '', regex=True)
    )

    df[col] = pd.to_numeric(df[col], errors='coerce')

df.dropna(
    subset=['domestic_revenue', 'opening_theaters', 'release_days'],
    inplace=True
)


# 5. MPAA Distribution

plt.figure(figsize=(10, 5))
sb.countplot(data=df, x='MPAA')
plt.title('MPAA Distribution')
plt.xticks(rotation=45)
plt.show()


# 6. Average Revenue Based on MPAA

print(df.groupby('MPAA')['domestic_revenue'].mean())


# 7. Numerical Features Distribution

features = [
    'domestic_revenue',
    'opening_theaters',
    'release_days'
]

plt.figure(figsize=(15, 5))

for i, col in enumerate(features):
    plt.subplot(1, 3, i + 1)
    sb.histplot(df[col], kde=True)
    plt.title(col)

plt.tight_layout()
plt.show()


# 8. Log Transformation

for col in features:
    df[col] = np.log1p(df[col].clip(lower=0))


plt.figure(figsize=(15, 5))

for i, col in enumerate(features):
    plt.subplot(1, 3, i + 1)
    sb.histplot(df[col], kde=True)
    plt.title(col)

plt.tight_layout()
plt.show()


# 9. Genre Encoding

vectorizer = CountVectorizer()

genre_features = vectorizer.fit_transform(
    df['genres'].astype(str)
).toarray()

genres = vectorizer.get_feature_names_out()

for i, name in enumerate(genres):
    df[name] = genre_features[:, i]

df.drop('genres', axis=1, inplace=True)


# 10. Remove Rare Genre Columns

genre_columns = list(genres)

removed = 0

for col in genre_columns:

    if col in df.columns:

        if (df[col] == 0).mean() > 0.95:
            removed += 1
            df.drop(col, axis=1, inplace=True)

print("Removed Genre Columns:", removed)
print("Dataset Shape:", df.shape)


# 11. Label Encoding

for col in ['distributor', 'MPAA']:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col].astype(str))


# 12. Correlation Heatmap

plt.figure(figsize=(12, 10))

correlation = df.select_dtypes(
    include=np.number
).corr()

sb.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Feature Correlation')
plt.tight_layout()
plt.show()


# 13. Split Features and Target

X = df.drop(
    ['title', 'domestic_revenue'],
    axis=1
)

Y = df['domestic_revenue']

X_train, X_val, Y_train, Y_val = train_test_split(
    X,
    Y,
    test_size=0.1,
    random_state=22
)

print("Training Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)


# 14. Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# 15. XGBoost Regression

model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=22,
    objective='reg:squarederror'
)

model.fit(X_train, Y_train)


# 16. Training Evaluation

train_preds = model.predict(X_train)

print(
    "Training MAE:",
    mean_absolute_error(Y_train, train_preds)
)

print(
    "Training R2 Score:",
    r2_score(Y_train, train_preds)
)


# 17. Validation Evaluation

val_preds = model.predict(X_val)

print(
    "Validation MAE:",
    mean_absolute_error(Y_val, val_preds)
)

print(
    "Validation R2 Score:",
    r2_score(Y_val, val_preds)
)


# 18. Actual vs Predicted

plt.figure(figsize=(8, 6))

plt.scatter(Y_val, val_preds, alpha=0.6)

plt.xlabel('Actual Revenue')
plt.ylabel('Predicted Revenue')
plt.title('Actual vs Predicted Revenue')

plt.tight_layout()
plt.show()
