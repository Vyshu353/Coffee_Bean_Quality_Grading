import os
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

IMG_SIZE = (128, 128)

CLASSES = ["Dark", "Green", "Light", "Medium"]


def load_dataset(folder):

    images = []
    labels = []

    for label, category in enumerate(CLASSES):

        category_path = os.path.join(folder, category)

        for filename in os.listdir(category_path):

            if filename.lower().endswith((".png", ".jpg", ".jpeg")):

                image_path = os.path.join(category_path, filename)

                img = load_img(image_path, target_size=IMG_SIZE)

                img_array = img_to_array(img)

                # Normalize pixel values
                img_array = img_array / 255.0

                images.append(img_array)
                labels.append(label)

    return np.array(images), np.array(labels)


# Load training data
X_train, y_train = load_dataset(TRAIN_DIR)

# Load testing data
X_test, y_test = load_dataset(TEST_DIR)


print("PREPROCESSING COMPLETED")
print("-" * 40)

print("Training images shape:", X_train.shape)
print("Training labels shape:", y_train.shape)

print("Testing images shape:", X_test.shape)
print("Testing labels shape:", y_test.shape)

print("Minimum pixel value:", X_train.min())
print("Maximum pixel value:", X_train.max())
