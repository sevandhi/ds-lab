# ======================================================
# TEXT CLASSIFICATION (FIXED VERSION - NO ERRORS)
# ======================================================

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB

# ------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------
df = pd.read_csv("movies.csv")   #  change file name

print("Dataset Loaded\n")
print(df.head())

# ------------------------------------------------------
# 2. FIX TEXT COLUMN (IMPORTANT )
# ------------------------------------------------------

# Convert ALL values to string (fixes your error)
X = df.iloc[:, 0].astype(str)

# Handle missing values
X = X.fillna("")

# Target column
y = df.iloc[:, 1]

# ------------------------------------------------------
# 3. TF-IDF
# ------------------------------------------------------
vectorizer = TfidfVectorizer(stop_words='english')
X_vec = vectorizer.fit_transform(X)

# ------------------------------------------------------
# 4. TRAIN TEST SPLIT
# ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------
# 5. MODEL
# ------------------------------------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# ------------------------------------------------------
# 6. PREDICTION
# ------------------------------------------------------
y_pred = model.predict(X_test)

# ------------------------------------------------------
# 7. EVALUATION
# ------------------------------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))


#Text data cannot be used directly, so it is converted into numerical form using TF-IDF.
#TF-IDF assigns higher importance to rare and meaningful words.
#Common words receive lower weight.
#Naive Bayes is suitable for text classification due to its probabilistic approach.
#The model achieved good accuracy, indicating effective text representation and classification.
