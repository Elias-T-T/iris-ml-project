"""
Iris Flower Classifier — Beginner ML Project
============================================
This script trains a Decision Tree to classify Iris flowers
into 3 species: Setosa, Versicolor, and Virginica.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load the dataset ──────────────────────────────────────────────────────
print("Loading Iris dataset...")
iris = load_iris()

X = iris.data          # Features: sepal length, sepal width, petal length, petal width
y = iris.target        # Labels: 0=Setosa, 1=Versicolor, 2=Virginica
class_names = iris.target_names

print(f"  Total samples : {len(X)}")
print(f"  Features      : {iris.feature_names}")
print(f"  Classes       : {list(class_names)}")

# ── 2. Split into train / test sets ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% for testing
    random_state=42,     # Seed for reproducibility
    stratify=y           # Keep class balance in both splits
)

print(f"\nTrain samples : {len(X_train)}")
print(f"Test  samples : {len(X_test)}")

# ── 3. Train the model ───────────────────────────────────────────────────────
print("\nTraining Decision Tree...")
model = DecisionTreeClassifier(
    max_depth=4,         # Limit tree depth to avoid overfitting
    random_state=42
)
model.fit(X_train, y_train)
print("  Training complete!")

# ── 4. Evaluate ──────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*45}")
print(f"  Accuracy: {accuracy * 100:.2f}%")
print(f"{'='*45}")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# ── 5. Confusion matrix plot ─────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True, fmt="d",
    xticklabels=class_names,
    yticklabels=class_names,
    cmap="Blues"
)
plt.title("Confusion Matrix — Iris Classifier")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Confusion matrix saved → confusion_matrix.png")
