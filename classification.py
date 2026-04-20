# ======================================================
# UNIVERSAL CLASSIFICATION CODE (NO ERRORS)
# ======================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------
df = pd.read_csv("movies.csv")   # change file name

print("Dataset Loaded\n")
print(df.head())

# ------------------------------------------------------
# 2. HANDLE MISSING VALUES (IMPORTANT )
# ------------------------------------------------------

# Separate numeric & categorical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Fill numeric with mean
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Fill categorical with mode
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Check again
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
# 4. SCALING
# ------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------------------
# 5. TRAIN TEST SPLIT
# ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------
# 6. MODEL 1: RANDOM FOREST
# ------------------------------------------------------
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
y_pred1 = rf.predict(X_test)

# ------------------------------------------------------
# 7. MODEL 2: LOGISTIC REGRESSION
# ------------------------------------------------------
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred2 = lr.predict(X_test)

# ------------------------------------------------------
# 8. RESULTS
# ------------------------------------------------------
print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred1))
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred2))