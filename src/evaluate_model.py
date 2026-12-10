import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from tensorflow.keras.models import load_model
from preprocessing import X_test, y_test

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "coffee_bean_cnn.keras"
)

CLASSES = ["Dark", "Green", "Light", "Medium"]

# Load trained CNN model
model = load_model(MODEL_PATH)

# Predict test images
predictions = model.predict(X_test)

y_pred = np.argmax(predictions, axis=1)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nCOFFEE BEAN MODEL EVALUATION")
print("-" * 40)

print(f"Testing Accuracy: {accuracy * 100:.2f}%")

# Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=CLASSES
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.title("Coffee Bean Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()
plt.show()
