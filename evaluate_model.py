import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# Load trained model
model = load_model("../results/crack_detection_model.h5")

# Dataset path
dataset_path = "../data"

img_size = 224

datagen = ImageDataGenerator(rescale=1./255)

data_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# Predictions
predictions = model.predict(data_generator)

y_pred = (predictions > 0.5).astype(int)
y_true = data_generator.classes

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Negative","Positive"],
            yticklabels=["Negative","Positive"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix for Crack Detection Model")

plt.savefig("../figures/confusion_matrix.png")
plt.show()

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))
