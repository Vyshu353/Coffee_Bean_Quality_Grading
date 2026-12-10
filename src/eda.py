import os
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CLASSES = ["Dark", "Green", "Light", "Medium"]

train_counts = []

for category in CLASSES:
    folder = os.path.join(DATASET_DIR, "train", category)

    count = len([
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    train_counts.append(count)

# Display dataset distribution
plt.figure(figsize=(9, 5))

sns.barplot(x=CLASSES, y=train_counts)

plt.title("Coffee Bean Training Dataset Distribution")
plt.xlabel("Coffee Bean Category")
plt.ylabel("Number of Images")

plt.tight_layout()
plt.show()