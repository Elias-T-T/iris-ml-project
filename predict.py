"""
Make predictions with the trained Iris classifier.
Run train.py first, then use this to predict new flowers.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Re-train quickly (in a real project, you'd save/load the model)
iris = load_iris()
X, y = iris.data, iris.target
X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

class_names = iris.target_names

# ── Predict some new flowers ─────────────────────────────────────────────────
# Format: [sepal_length, sepal_width, petal_length, petal_width] in cm
new_flowers = np.array([
    [5.1, 3.5, 1.4, 0.2],  # Likely Setosa
    [6.7, 3.0, 5.2, 2.3],  # Likely Virginica
    [5.8, 2.7, 4.1, 1.0],  # Likely Versicolor
])

predictions = model.predict(new_flowers)
probabilities = model.predict_proba(new_flowers)

print("Iris Flower Predictions")
print("=" * 50)
for i, (flower, pred) in enumerate(zip(new_flowers, predictions)):
    conf = probabilities[i][pred] * 100
    print(f"\nFlower {i+1}: {flower}")
    print(
        f"  → Predicted: {class_names[pred].capitalize()} ({conf:.0f}% confidence)")
# this code will predict the class of new iris flowers based on their measurements and print the results with confidence levels.
