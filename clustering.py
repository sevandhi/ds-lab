# ======================================================
# UNIVERSAL CLUSTERING CODE (WORKS FOR ANY DATASET)
# ======================================================

import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------
df = pd.read_csv("movies.csv")   #  change file name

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

# Convert categorical → numeric
df = pd.get_dummies(df)

# ------------------------------------------------------
# 3. SCALING
# ------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# ------------------------------------------------------
# 4. MODEL 1: K-MEANS
# ------------------------------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
labels1 = kmeans.fit_predict(X_scaled)

# ------------------------------------------------------
# 5. MODEL 2: HIERARCHICAL
# ------------------------------------------------------
hier = AgglomerativeClustering(n_clusters=3)
labels2 = hier.fit_predict(X_scaled)

# ------------------------------------------------------
# 6. EVALUATION
# ------------------------------------------------------
score1 = silhouette_score(X_scaled, labels1)
score2 = silhouette_score(X_scaled, labels2)

print("\nKMeans Silhouette Score:", score1)
print("Hierarchical Silhouette Score:", score2)


#Clustering is an unsupervised learning technique.
#Two models (K-Means and Hierarchical) were applied.
#K-Means works well for spherical clusters.
#Hierarchical clustering builds clusters step-by-step.
#Silhouette score evaluates clustering quality.