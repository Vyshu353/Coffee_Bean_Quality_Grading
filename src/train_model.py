
import os
import json
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

from preprocessing import X_train, y_train


# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
HISTORY_DIR = os.path.join(BASE_DIR, "model_histories")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)


# ==================================================
# 2. SPLIT DATASET
# ==================================================

X_train_new, X_val, y_train_new, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# ==================================================
# 3. ENCODE LABELS
# ==================================================

y_train_encoded = to_categorical(y_train_new, num_classes=4)
y_val_encoded = to_categorical(y_val, num_classes=4)


# ==================================================
# 4. BUILD CNN MODEL
# ==================================================

model = Sequential([

    Input(shape=(128, 128, 3)),

    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.5),

    Dense(4, activation="softmax")
])


# ==================================================
# 5. COMPILE MODEL
# ==================================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ==================================================
# 6. EARLY STOPPING
# ==================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)


# ==================================================
# 7. MODEL SUMMARY
# ==================================================

model.summary()


# ==================================================
# 8. TRAIN CNN
# ==================================================

print("\nStarting CNN Training...\n")

history = model.fit(
    X_train_new,
    y_train_encoded,
    validation_data=(X_val, y_val_encoded),
    epochs=15,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)


# ==================================================
# 9. SAVE TRAINED MODEL
# ==================================================

model_path = os.path.join(
    MODEL_DIR,
    "coffee_bean_cnn.keras"
)

model.save(model_path)

print("CNN model saved:", model_path)


# ==================================================
# 10. SAVE TRAINING HISTORY
# ==================================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

history_path = os.path.join(
    HISTORY_DIR,
    "cnn_history.json"
)

with open(history_path, "w") as file:
    json.dump(history_data, file, indent=4)

print("CNN training history saved:", history_path)


# ==================================================
# 11. PLOT ACCURACY
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "cnn_accuracy.png")
)

plt.show()
plt.close()


# ==================================================
# 12. PLOT LOSS
# ==================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "cnn_loss.png")
)

plt.show()
plt.close()


# ==================================================
# 13. TRAINING COMPLETED
# ==================================================

print("\n" + "=" * 45)
print("CNN TRAINING COMPLETED!")
print("Model saved successfully!")
print("Training history saved successfully!")
print("Accuracy and Loss graphs saved!")
print("=" * 45)
