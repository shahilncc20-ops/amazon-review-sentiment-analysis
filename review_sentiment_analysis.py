"""Amazon Product Review Sentiment Analysis - Week 3
Tools: Python, Pandas, NumPy, Scikit-learn (works in Google Colab)

Steps: load data -> clean text -> TF-IDF features -> train/test split
       -> train model -> evaluate (accuracy, F1) -> predict new reviews
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# ---------------------------------------------------------------
# STEP 1: Load data
# Option A (default): build a sample review dataset in code.
# Option B (better): use a real Amazon reviews CSV from Kaggle:
#   df = pd.read_csv("reviews.csv")[["review_text", "sentiment"]]
#   (make sure the labels are "positive" / "negative")
# ---------------------------------------------------------------
np.random.seed(42)
products = ["phone", "headphones", "laptop", "charger", "keyboard", "watch", "tablet", "speaker"]
pos_open = ["Excellent", "Love this", "Very happy with the", "Amazing", "Great", "Really good", "Superb", "Impressed by the"]
neg_open = ["Terrible", "Very disappointed with the", "Worst", "Poor", "Awful", "Really bad", "Regret buying the", "Unhappy with the"]
pos_end = ["works perfectly", "great value for money", "fast delivery", "excellent build quality",
           "battery lasts long", "highly recommended", "exactly as described", "easy to use", "five stars"]
neg_end = ["stopped working in a week", "waste of money", "arrived damaged", "very slow and laggy",
           "poor build quality", "not as described", "do not buy", "support was useless", "battery dies quickly"]
neutral = ["delivery was late", "a bit expensive", "packaging was average", "setup took some time",
           "colour is slightly different", "okay for the price"]


def make_review(label):
    p = np.random.choice(products)
    opener = np.random.choice(pos_open if label == "positive" else neg_open)
    ending = np.random.choice(pos_end if label == "positive" else neg_end)
    text = f"{opener} {p}, {ending}"
    if np.random.rand() < 0.5:                      # add a neutral comment
        text += f", but {np.random.choice(neutral)}"
    if np.random.rand() < 0.08:                     # a few mixed/ambiguous reviews
        other = np.random.choice(neg_end if label == "positive" else pos_end)
        text += f" and {other}"
    return text


rows = []
for _ in range(300):
    rows.append((make_review("positive"), "positive"))
    rows.append((make_review("negative"), "negative"))

df = pd.DataFrame(rows, columns=["review", "sentiment"]).sample(frac=1, random_state=1)
df.loc[df.sample(frac=0.02, random_state=3).index, "review"] = np.nan  # missing text
print("Reviews loaded:", len(df))
print(df.head(), "\n")

# ---------------------------------------------------------------
# STEP 2: Clean the text
# ---------------------------------------------------------------
print("Missing reviews:", df["review"].isnull().sum())
df = df.dropna(subset=["review"]).drop_duplicates()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # keep only letters
    return re.sub(r"\s+", " ", text).strip()


df["clean"] = df["review"].apply(clean_text)
df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})
print("Unique reviews after cleaning:", len(df))
print(df["sentiment"].value_counts(), "\n")

# ---------------------------------------------------------------
# STEP 3: Convert text to numbers (TF-IDF) and split train/test
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("Train size:", X_train_vec.shape, "| Test size:", X_test_vec.shape, "\n")

# ---------------------------------------------------------------
# STEP 4: Train two models and compare
# ---------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
}
scores = {}
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    pred = model.predict(X_test_vec)
    scores[name] = (accuracy_score(y_test, pred), f1_score(y_test, pred))
    print(f"{name}: accuracy = {scores[name][0]:.3f}, F1 = {scores[name][1]:.3f}")

best_name = max(scores, key=lambda k: scores[k][1])
best = models[best_name]
print("\nBest model:", best_name, "\n")

# ---------------------------------------------------------------
# STEP 5: Detailed evaluation of the best model
# ---------------------------------------------------------------
pred = best.predict(X_test_vec)
print(classification_report(y_test, pred, target_names=["negative", "positive"]))

ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                       display_labels=["negative", "positive"]).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("confusion_matrix.png", dpi=120)
plt.show()

# ---------------------------------------------------------------
# STEP 6: Predict sentiment of new reviews
# ---------------------------------------------------------------
new_reviews = [
    "This phone is fantastic, super fast and the camera is great",
    "Horrible charger, it stopped working in two days",
    "Not worth the money, very disappointed",
    "Great sound quality, I love these headphones",
]
for review in new_reviews:
    vec = vectorizer.transform([clean_text(review)])
    label = "POSITIVE" if best.predict(vec)[0] == 1 else "NEGATIVE"
    print(f"{label:<9} | {review}")
