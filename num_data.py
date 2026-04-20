# ======================================================
# NUMERICAL DATASET (WORKING VERSION FOR VS CODE)
# ======================================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

# ------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------
df = pd.read_csv("movies.csv")   # ✅ your file name

print("Dataset Loaded\n")
print(df.head())

# ------------------------------------------------------
# 2. HANDLE MISSING VALUES
# ------------------------------------------------------
df.fillna(df.mean(numeric_only=True), inplace=True)

# ------------------------------------------------------
# 3. EDA
# ------------------------------------------------------
print("\nSummary:\n", df.describe())

df.hist(figsize=(10,8))
plt.show()

# ------------------------------------------------------
# 4. FEATURES & TARGET
# ------------------------------------------------------
target_column = df.columns[-1]

X = df.drop(target_column, axis=1)
y = df[target_column]

X = pd.get_dummies(X)

# ------------------------------------------------------
# 5. SCALING
# ------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------------------
# 6. SPLIT
# ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------
# 7. MODEL
# ------------------------------------------------------
model = RandomForestClassifier()
model.fit(X_train, y_train)

# ------------------------------------------------------
# 8. PREDICTION
# ------------------------------------------------------
y_pred = model.predict(X_test)

# ------------------------------------------------------
# 9. RESULT
# ------------------------------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))