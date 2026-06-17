# 🐱🐶 Cat vs Dog Image Classification using SVM

A Machine Learning project that classifies **Cat** and **Dog** images using **Support Vector Machine (SVM)** with **Histogram of Oriented Gradients (HOG)** feature extraction.

---

## 📌 Overview

This project demonstrates a classical Machine Learning approach for binary image classification. Instead of using deep learning models like CNNs, it extracts **HOG (Histogram of Oriented Gradients)** features from images and trains an **SVM (Support Vector Machine)** classifier to distinguish between cats and dogs.

---

## ✨ Features

* ✅ Cat vs Dog Image Classification
* ✅ HOG Feature Extraction
* ✅ Support Vector Machine (SVM)
* ✅ Model Training & Prediction
* ✅ Save & Load Trained Model
* ✅ Interactive Image Selection
* ✅ Classification Report
* ✅ Confusion Matrix Visualization

---

## 🛠️ Technologies Used

* Python
* OpenCV
* NumPy
* Scikit-learn
* Scikit-image
* Matplotlib
* Seaborn
* Joblib

---

## 📂 Project Structure

```text
Cat-vs-Dog-Image-Classification-using-SVM
│
├── dataset/
│   ├── training_set/
│   └── test_set/
│
├── screenshots/
│   ├── training_output.png
│   ├── confusion_matrix.png
│   ├── prediction_cat.png
│   └── prediction_dog.png
│
├── predict.py
├── svm_classifier.py
├── requirements.txt
├── README.md
├── sample_test.jpg
└── .gitignore
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/Pankaj70768/Cat-vs-Dog-Image-Classification-using-SVM.git
```

### Move into the project folder

```bash
cd Cat-vs-Dog-Image-Classification-using-SVM
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python svm_classifier.py
```

The script will:

* Load the training images
* Extract HOG features
* Train the SVM classifier
* Display Accuracy
* Generate Classification Report
* Generate Confusion Matrix
* Save the trained model as `svm_model.pkl`

---

## 🔍 Predict an Image

Run:

```bash
python predict.py
```

A file picker will open.

Select any Cat or Dog image.

The trained model will predict whether the selected image is:

* 🐱 Cat
* 🐶 Dog

---

## 📊 Model Performance

| Metric             |                        Value |
| ------------------ | ---------------------------: |
| Algorithm          | Support Vector Machine (SVM) |
| Feature Extraction |                          HOG |
| Accuracy           |                   **73–75%** |
| Precision          |                     **0.74** |
| Recall             |                     **0.73** |
| F1 Score           |                     **0.73** |

> Accuracy may vary slightly depending on the train-test split and selected images.

---

# 📸 Project Screenshots

## 💻 Training Output

![Training Output](screenshots/training_output.png)

---

## 📈 Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

---

## 🐱 Cat Prediction

![Cat Prediction](screenshots/prediction_cat.png)

---

## 🐶 Dog Prediction

![Dog Prediction](screenshots/prediction_dog.png)

---

## 📦 Requirements

```text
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

**Pankaj**

**GitHub**

https://github.com/Pankaj70768

**LinkedIn**

https://www.linkedin.com/in/pankaj-kumar-378b4229b

---

## ⭐ Support

If you found this project helpful, please consider giving it a ⭐ on GitHub.
