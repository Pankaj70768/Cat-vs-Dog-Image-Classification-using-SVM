# 🐱🐶 Cat vs Dog Image Classification using SVM

A Machine Learning project that classifies **Cat** and **Dog** images using **Support Vector Machine (SVM)** and **Histogram of Oriented Gradients (HOG)** feature extraction.

---

## 📌 Project Overview

This project uses classical Machine Learning techniques to classify images of cats and dogs.

Instead of using Deep Learning, this project extracts HOG features from images and trains an SVM classifier for binary image classification.

---

## 🚀 Features

- ✅ Cat vs Dog Image Classification
- ✅ HOG Feature Extraction
- ✅ Support Vector Machine (SVM)
- ✅ Image Prediction
- ✅ Model Saving & Loading
- ✅ Classification Report
- ✅ Confusion Matrix Visualization
- ✅ Interactive Image Selection

---

## 🛠 Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- Scikit-image
- Matplotlib
- Seaborn
- Joblib

---

## 📂 Project Structure

```
Cat-vs-Dog-Image-Classification-using-SVM
│
├── predict.py
├── svm_classifier.py
├── requirements.txt
├── README.md
├── sample_test.jpg
├── .gitignore
│
└── dataset/
    ├── training_set/
    └── test_set/
```

---

## ⚙ Installation

Clone the repository

```bash
git clone https://github.com/Pankaj70768/Cat-vs-Dog-Image-Classification-using-SVM.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶ Train the Model

```bash
python svm_classifier.py
```

---

## 🔍 Predict an Image

```bash
python predict.py
```

A file picker will open.

Select any Cat or Dog image.

The model predicts whether the image is a **Cat 🐱** or **Dog 🐶**.

---

## 📊 Model Performance

- Algorithm: Support Vector Machine (SVM)
- Feature Extraction: Histogram of Oriented Gradients (HOG)
- Accuracy: **~73–75%** (depends on train/test split)

---

## 📈 Confusion Matrix

(Add your confusion matrix screenshot here)

```
screenshots/confusion_matrix.png
```

---

## 🖼 Prediction Example

(Add your prediction screenshot here)

```
screenshots/prediction.png
```

---

## 📜 Classification Report

```
Precision : ~0.74

Recall : ~0.73

F1 Score : ~0.73

Accuracy : ~73.5%
```

---

## 📦 Requirements

```
opencv-python
numpy
matplotlib
seaborn
scikit-image
scikit-learn
joblib
```

---

## 👨‍💻 Author

**Pankaj Kumar**

GitHub:
https://github.com/Pankaj70768

LinkedIn:
https://www.linkedin.com/in/pankaj-kumar-378b4229b

---

⭐ If you like this project, don't forget to Star this repository!
