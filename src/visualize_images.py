
import os
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")

CLASSES = ["Dark", "Green", "Light", "Medium"]

plt.figure(figsize=(12, 8))

for i, category in enumerate(CLASSES):

    folder = os.path.join(TRAIN_DIR, category)

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    image_path = os.path.join(folder, images[0])

    image = Image.open(image_path)

    plt.subplot(2, 2, i + 1)
    plt.imshow(image)
    plt.title(category)
    plt.axis("off")

plt.suptitle("Coffee Bean Quality Categories")
plt.tight_layout()
plt.show()
