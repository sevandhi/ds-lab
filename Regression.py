# ======================================================
# UNIVERSAL REGRESSION CODE (WORKS FOR ANY DATASET)
# ======================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# ------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------
df = pd.read_csv("movies.csv")   # 🔁 change file name

print("Dataset Loaded\n")
print(df.head())

# ------------------------------------------------------
# 2. HANDLE MISSING VALUES
# ------------------------------------------------------

# Numeric & categorical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Fill missing values
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after cleaning:\n", df.isnull().sum())

# ------------------------------------------------------
# 3. FEATURES & TARGET
# ------------------------------------------------------
target_column = df.columns[-1]

X = df.drop(target_column, axis=1)
y = df[target_column]

# Convert categorical → numeric
X = pd.get_dummies(X)

# ------------------------------------------------------
# 4. TRAIN TEST SPLIT
# ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------
# 5. MODEL 1: LINEAR REGRESSION
# ------------------------------------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred1 = lr.predict(X_test)

# ------------------------------------------------------
# 6. MODEL 2: RANDOM FOREST
# ------------------------------------------------------
rf = RandomForestRegressor()
rf.fit(X_train, y_train)
y_pred2 = rf.predict(X_test)

# ------------------------------------------------------
# 7. RESULTS
# ------------------------------------------------------
print("\nLinear Regression MSE:", mean_squared_error(y_test, y_pred1))
print("Random Forest MSE:", mean_squared_error(y_test, y_pred2))

print("\nLinear Regression R2:", r2_score(y_test, y_pred1))
print("Random Forest R2:", r2_score(y_test, y_pred2))