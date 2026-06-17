import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt

from tkinter import Tk
from tkinter.filedialog import askopenfilename
from skimage.feature import hog

# Hide Tkinter Window
Tk().withdraw()

# Select Image
image_path = askopenfilename(
    title="Select a Cat or Dog Image",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
)

if image_path == "":
    print("No image selected!")
    exit()

# Load Trained Model
model = joblib.load("svm_model.pkl")

# Read Image
image = cv2.imread(image_path)

if image is None:
    print("Unable to read image!")
    exit()

# Keep original image for display
display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize image (same as training)
image = cv2.resize(image, (128, 128))

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Extract HOG Features (SAME SETTINGS AS TRAINING)
features = hog(
    gray,
    orientations=12,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys"
)

features = np.array(features).reshape(1, -1)

# Prediction
prediction = model.predict(features)

label = "Cat 🐱" if prediction[0] == 0 else "Dog 🐶"

print("\nPrediction:", label)

# Display Image
plt.figure(figsize=(6,6))
plt.imshow(display_image)
plt.title(f"Prediction: {label}", fontsize=16)
plt.axis("off")
plt.show()