# 🌽 Maize Leaf Disease Detection using Transfer Learning and Explainable AI

## Overview

This project presents an intelligent maize leaf disease classification system using Deep Learning and Transfer Learning. The system automatically classifies maize leaf images into four disease categories and provides explainable predictions using Grad-CAM.

The project compares multiple CNN-based architectures and deploys the best-performing model through a Streamlit web application.

---

## Disease Classes

- Healthy
- Common Rust
- Gray Leaf Spot
- Northern Leaf Blight

---

## Features

- Image preprocessing and augmentation
- Transfer Learning
- Multiple CNN model comparison
- Explainable AI (Grad-CAM)
- Interactive Streamlit web application
- Real-time disease prediction

---

## Deep Learning Models

| Model | Type |
|--------|------|
| Baseline CNN | Custom CNN |
| MobileNetV2 | Transfer Learning |
| ResNet50 | Transfer Learning |
| EfficientNetB0 | Transfer Learning |

---

## Technologies

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Ngrok

---

## Methodology

1. Image preprocessing
2. Data augmentation
3. Model training
4. Transfer learning
5. Model evaluation
6. Explainable AI using Grad-CAM
7. Web deployment using Streamlit

---

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report
- Composite Score

---

## Results

| Model | Test Accuracy |
|--------|--------------:|
| CNN | 96.82% |
| MobileNetV2 | 95.73% |
| ResNet50 | 97.37% |
| **EfficientNetB0** | **97.91%** |

EfficientNetB0 achieved the highest classification accuracy, lowest loss, and strongest overall generalization performance.

---

## Explainable AI

Grad-CAM was integrated to visualize the regions of maize leaf images that influenced the model's predictions, improving transparency and interpretability.

---

## Deployment

The final model was deployed using:

- Streamlit
- Ngrok

The application allows users to upload maize leaf images and receive:

- Disease prediction
- Confidence score
- Real-time inference

---

## Project Structure

```
project/
│
├── dataset/
├── models/
├── notebooks/
├── app/
├── images/
├── requirements.txt
└── README.md
```

---

## Future Improvements

- Mobile application
- Cloud deployment
- Support for additional crop diseases
- Larger and more diverse datasets

---

## Author

**Ephrem Ftye**

B.Sc. in Data Science

Bahir Dar University
