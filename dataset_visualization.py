import os
import random
import matplotlib.pyplot as plt
from PIL import Image

# Dataset folders
positive_path = "../data/Positive"
negative_path = "../data/Negative"

# Select random images
pos_images = random.sample(os.listdir(positive_path), 3)
neg_images = random.sample(os.listdir(negative_path), 3)

plt.figure(figsize=(10,5))

# Show crack images
for i, img in enumerate(pos_images):
    image = Image.open(os.path.join(positive_path, img))
    plt.subplot(2,3,i+1)
    plt.imshow(image)
    plt.title("Crack")
    plt.axis("off")

# Show non-crack images
for i, img in enumerate(neg_images):
    image = Image.open(os.path.join(negative_path, img))
    plt.subplot(2,3,i+4)
    plt.imshow(image)
    plt.title("No Crack")
    plt.axis("off")

plt.tight_layout()

plt.savefig("../figures/dataset_samples.png")

plt.show()
