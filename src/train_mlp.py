
import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TRAIN_DIR = os.path.join(
    BASE_DIR, "dataset", "train"
)

TEST_DIR = os.path.join(
    BASE_DIR, "dataset", "test"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

HISTORY_DIR = os.path.join(
    BASE_DIR, "model_histories"
)

GRAPH_DIR = os.path.join(
    BASE_DIR, "graphs"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR, "coffee_bean_mlp.keras"
)

METRICS_PATH = os.path.join(
    BASE_DIR, "model_metrics.json"
)

HISTORY_PATH = os.path.join(
    HISTORY_DIR, "mlp_history.json"
)

CLASSES = [
    "Dark",
    "Green",
    "Light",
    "Medium"
]

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 20

tf.keras.utils.set_random_seed(42)


# =====================================================
# 2. LOAD TRAINING DATASET
# =====================================================

print("Loading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=CLASSES,
    shuffle=True,
    seed=42
)


# =====================================================
# 3. LOAD TESTING DATASET
# =====================================================

print("Loading testing dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=CLASSES,
    shuffle=False
)

print("Classes:", train_ds.class_names)


# =====================================================
# 4. NORMALIZATION
# =====================================================

normalization = tf.keras.layers.Rescaling(
    1.0 / 255
)


# =====================================================
# 5. BUILD MLP MODEL
# =====================================================

print("\nBuilding MLP model...")

model = Sequential([

    Input(shape=(128, 128, 3)),

    normalization,

    Flatten(),

    Dense(
        512,
        activation="relu"
    ),

    Dropout(0.4),

    Dense(
        256,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        128,
        activation="relu"
    ),

    Dense(
        4,
        activation="softmax"
    )

])

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()


# =====================================================
# 6. CALLBACKS
# =====================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    )

]


# =====================================================
# 7. TRAIN MLP MODEL
# =====================================================

print("\nStarting MLP training...")

history = model.fit(

    train_ds,

    validation_data=test_ds,

    epochs=EPOCHS,

    callbacks=callbacks,

    verbose=1

)


# =====================================================
# 8. EVALUATE MODEL
# =====================================================

print("\nEvaluating MLP model...")

loss, accuracy = model.evaluate(
    test_ds,
    verbose=1
)

probabilities = model.predict(
    test_ds,
    verbose=1
)

actual = np.concatenate([
    labels.numpy()
    for _, labels in test_ds
])

predicted = np.argmax(
    probabilities,
    axis=1
)

confusion = tf.math.confusion_matrix(
    actual,
    predicted,
    num_classes=4
).numpy()

correct = int(np.sum(actual == predicted))

total = len(actual)

class_accuracy = {}

for i, category in enumerate(CLASSES):

    class_total = int(np.sum(actual == i))

    class_correct = int(
        confusion[i, i]
    )

    class_accuracy[category] = (
        round(class_correct / class_total * 100, 2)
        if class_total else 0
    )

accuracy_percent = correct / total * 100


# =====================================================
# 9. SAVE MODEL
# =====================================================

model.save(MODEL_PATH)

print("\nMLP MODEL SAVED SUCCESSFULLY!")
print("Model path:", MODEL_PATH)


# =====================================================
# 10. SAVE TRAINING HISTORY
# =====================================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        history_data,
        file,
        indent=4
    )

print("\nMLP training history saved!")
print("History path:", HISTORY_PATH)


# =====================================================
# 11. SAVE EVALUATION RESULTS
# =====================================================

result = {

    "accuracy": round(
        accuracy_percent, 2
    ),

    "loss": round(
        float(loss), 4
    ),

    "test_images": int(total),

    "correct_predictions": correct,

    "class_accuracy": class_accuracy,

    "confusion_matrix": confusion.tolist()

}

all_results = {}

if os.path.exists(METRICS_PATH):

    try:

        with open(
            METRICS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            all_results = json.load(file)

    except (json.JSONDecodeError, OSError):

        all_results = {}

all_results["MLP"] = result

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_results,
        file,
        indent=4
    )

print("MLP evaluation metrics saved!")


# =====================================================
# 12. TRAINING ACCURACY GRAPH
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("MLP Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "mlp_accuracy.png")
)

plt.show()
plt.close()


# =====================================================
# 13. TRAINING LOSS GRAPH
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("MLP Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.legend()
plt.grid()

plt.savefig(
    os.path.join(GRAPH_DIR, "mlp_loss.png")
)

plt.show()
plt.close()


# =====================================================
# 14. FINAL OUTPUT
# =====================================================

print("\n" + "=" * 45)

print("MLP TRAINING COMPLETED!")

print("=" * 45)

print("Testing Accuracy:", round(accuracy_percent, 2), "%")

print("Correct Predictions:", correct)

print("Total Testing Images:", total)

print("\nConfusion Matrix:")

print(confusion)

print("\nClass-wise Accuracy:")

for category, value in class_accuracy.items():

    print(category, ":", value, "%")

print("\nModel saved successfully.")
print("History saved successfully.")
print("Metrics saved successfully.")
print("Accuracy and Loss graphs saved.")

print("\nProcess finished successfully!")
