
import os
import pandas as pd

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Coffee bean categories
CLASSES = ["Dark", "Green", "Light", "Medium"]

def check_dataset():

    print("COFFEE BEAN QUALITY GRADING")
    print("-" * 40)

    for split, folder in [("Training", TRAIN_DIR), ("Testing", TEST_DIR)]:

        print(f"\n{split} Dataset")

        total = 0

        for category in CLASSES:

            category_path = os.path.join(folder, category)

            if not os.path.isdir(category_path):
                print(f"{category}: Folder not found")
                continue

            images = [
                file for file in os.listdir(category_path)
                if file.lower().endswith((".png", ".jpg", ".jpeg"))
            ]

            count = len(images)
            total += count

            print(f"{category}: {count} images")

        print(f"Total {split} images: {total}")

if __name__ == "__main__":
    check_dataset()