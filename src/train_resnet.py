
import os
import json
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import EarlyStopping

from preprocessing import X_train, y_train, X_test, y_test


# --------------------------------------------------
# 1. Project directories
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
HISTORY_DIR = os.path.join(BASE_DIR, "model_histories")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Prepare data for ResNet50
# --------------------------------------------------

X = preprocess_input(X_train.astype("float32") * 255.0)

X_test_resnet = preprocess_input(
    X_test.astype("float32") * 255.0
)

X_train_new, X_val, y_train_new, y_val = train_test_split(
    X,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# --------------------------------------------------
# 3. Load pretrained ResNet50
# --------------------------------------------------

base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(128, 128, 3)
)

base_model.trainable = False


# --------------------------------------------------
# 4. Build classification model
# --------------------------------------------------

model = Sequential([
    Input(shape=(128, 128, 3)),
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(4, activation="softmax")
])


# --------------------------------------------------
# 5. Compile model
# --------------------------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# --------------------------------------------------
# 6. Early stopping
# --------------------------------------------------

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)


# --------------------------------------------------
# 7. Model summary
# --------------------------------------------------

model.summary()


# --------------------------------------------------
# 8. Train ResNet50
# --------------------------------------------------

history = model.fit(
    X_train_new,
    y_train_new,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)


# --------------------------------------------------
# 9. Evaluate model
# --------------------------------------------------

test_loss, test_accuracy = model.evaluate(
    X_test_resnet,
    y_test,
    verbose=1
)

print("\nResNet50 Test Accuracy:", test_accuracy)
print("ResNet50 Test Loss:", test_loss)


# --------------------------------------------------
# 10. Save trained model
# --------------------------------------------------

model_path = os.path.join(
    MODEL_DIR,
    "coffee_bean_resnet50.keras"
)

model.save(model_path)


# --------------------------------------------------
# 11. Save training history as JSON
# --------------------------------------------------

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

history_path = os.path.join(
    HISTORY_DIR,
    "resnet50_history.json"
)

with open(history_path, "w") as file:
    json.dump(history_data, file, indent=4)

print("Training history saved:", history_path)


# --------------------------------------------------
# 12. Plot accuracy
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("ResNet50 Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "resnet50_accuracy.png")
)

plt.show()


# --------------------------------------------------
# 13. Plot loss
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("ResNet50 Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "resnet50_loss.png")
)

plt.show()


# --------------------------------------------------
# 14. Completion message
# --------------------------------------------------

print("\n===================================")
print("RESNET50 TRAINING COMPLETED!")
print("Model saved successfully!")
print("History saved successfully!")
print("Accuracy and Loss graphs saved!")
print("===================================")
