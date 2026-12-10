
import os
import json
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from preprocessing import X_train, y_train, X_test, y_test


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
# 2. IMPORT DATASET
# ==================================================

print("Dataset loaded successfully!")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# ==================================================
# 3. CORRECT INPUT SCALING
# ==================================================

# preprocessing.py normalizes images to 0-1.
# EfficientNetB0 expects pixel values in 0-255.

X_train = X_train.astype("float32") * 255.0
X_test = X_test.astype("float32") * 255.0


# ==================================================
# 4. SPLIT TRAINING AND VALIDATION DATA
# ==================================================

X_train_new, X_val, y_train_new, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# ==================================================
# 5. ENCODE LABELS
# ==================================================

y_train_encoded = to_categorical(y_train_new, num_classes=4)
y_val_encoded = to_categorical(y_val, num_classes=4)
y_test_encoded = to_categorical(y_test, num_classes=4)


# ==================================================
# 6. BUILD EFFICIENTNETB0 MODEL
# ==================================================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(128, 128, 3)
)

base_model.trainable = False

inputs = Input(shape=(128, 128, 3))

x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.4)(x)

outputs = Dense(4, activation="softmax")(x)

model = Model(inputs=inputs, outputs=outputs)


# ==================================================
# 7. COMPILE MODEL
# ==================================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==================================================
# 8. CALLBACKS
# ==================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    min_lr=0.000001
)


# ==================================================
# 9. TRAIN MODEL
# ==================================================

print("\nStarting EfficientNetB0 Training...\n")

history = model.fit(
    X_train_new,
    y_train_encoded,
    validation_data=(X_val, y_val_encoded),
    epochs=20,
    batch_size=32,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)


# ==================================================
# 10. EVALUATE MODEL
# ==================================================

print("\nEvaluating EfficientNetB0...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_encoded,
    verbose=1
)

print("\nEfficientNetB0 Test Accuracy:", test_accuracy)
print("EfficientNetB0 Test Loss:", test_loss)


# ==================================================
# 11. SAVE TRAINED MODEL
# ==================================================

model_path = os.path.join(
    MODEL_DIR,
    "coffee_bean_efficientnetb0.keras"
)

model.save(model_path)

print("\nModel saved at:", model_path)


# ==================================================
# 12. SAVE TRAINING HISTORY
# ==================================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

history_path = os.path.join(
    HISTORY_DIR,
    "efficientnetb0_history.json"
)

with open(history_path, "w") as file:
    json.dump(history_data, file, indent=4)

print("Training history saved at:", history_path)


# ==================================================
# 13. PLOT TRAINING ACCURACY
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

plt.title("EfficientNetB0 Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "efficientnetb0_accuracy.png")
)

plt.show()
plt.close()


# ==================================================
# 14. PLOT TRAINING LOSS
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

plt.title("EfficientNetB0 Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "efficientnetb0_loss.png")
)

plt.show()
plt.close()


# ==================================================
# 15. TRAINING COMPLETED
# ==================================================

print("\n" + "=" * 45)
print("EFFICIENTNETB0 TRAINING COMPLETED!")
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Model saved successfully!")
print("Training history saved successfully!")
print("Accuracy and Loss graphs saved!")
print("=" * 45)
