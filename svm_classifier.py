import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from skimage.feature import hog

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split

# ===========================
# Dataset Paths
# ===========================

train_cat_path = "dataset/training_set/cats"
train_dog_path = "dataset/training_set/dogs"

data = []
labels = []

# ===========================
# HOG Feature Extraction
# ===========================

def extract_features(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=12,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# ===========================
# Load Cat Images
# ===========================

print("Loading Cat Images...")

for img in os.listdir(train_cat_path)[:500]:

    path = os.path.join(train_cat_path, img)

    image = cv2.imread(path)

    if image is not None:

        image = cv2.resize(image, (128, 128))

        features = extract_features(image)

        data.append(features)

        labels.append(0)


# ===========================
# Load Dog Images
# ===========================

print("Loading Dog Images...")

for img in os.listdir(train_dog_path)[:500]:

    path = os.path.join(train_dog_path, img)

    image = cv2.imread(path)

    if image is not None:

        image = cv2.resize(image, (128, 128))

        features = extract_features(image)

        data.append(features)

        labels.append(1)


# ===========================
# Convert to NumPy Arrays
# ===========================

data = np.array(data)

labels = np.array(labels)


# ===========================
# Train Test Split
# ===========================

X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# ===========================
# Create SVM Model
# ===========================

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

print("\nTraining Started...\n")

model.fit(X_train, y_train)

print("Training Completed!\n")

# ===========================
# Prediction
# ===========================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy : {accuracy * 100:.2f}%")

# ===========================
# Save Model
# ===========================

joblib.dump(model, "svm_model.pkl")

print("Model Saved Successfully!\n")

# ===========================
# Classification Report
# ===========================

print("Classification Report\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Cat", "Dog"]
    )
)

# ===========================
# Confusion Matrix
# ===========================

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Cat","Dog"],
    yticklabels=["Cat","Dog"]
)

plt.xlabel("Predicted Label")

plt.ylabel("Actual Label")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.show()