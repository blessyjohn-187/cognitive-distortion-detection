import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib

# Load dataset
data = pd.read_csv("dataset.csv")

# Features and labels
X = data["text"]
y = data["distortion"]

# Split dataset (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

# Train model
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)

# ---------------- CONFUSION MATRIX ---------------- #
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n", cm)

# Labels (important for correct display)
labels = ["Catastrophizing", "Mind-Reading", "No Distortion",
          "Overgeneralization", "Personalization"]

plt.figure(figsize=(10,6))  # increase size

sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=labels,
            yticklabels=labels)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")

plt.xticks(rotation=45, ha="right")   # rotate x labels
plt.yticks(rotation=0)

plt.tight_layout()   # 🔥 VERY IMPORTANT (prevents cutting)

plt.savefig("confusion_matrix.png")
plt.show()
# -------------------------------------------------- #

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save trained model
joblib.dump(model, "cognitive_model.pkl")

print("✅ Model trained and evaluated successfully")