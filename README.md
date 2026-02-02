

# 🫁 Uncertainty-Aware Pneumonia Detection System

**Integrating Confidence Scoring & Threshold Optimization for Human-in-the-Loop Diagnostic Triage**

## 📌 Project Overview

This project presents an **uncertainty-aware deep learning system** for detecting pneumonia from chest X-ray images. Built using a **ResNet-18 CNN**, the system classifies images as **NORMAL** or **PNEUMONIA** while also providing **confidence scores** to support **human-in-the-loop medical decision-making**.

Unlike traditional binary AI classifiers, this model integrates **threshold optimization** to route only **high-confidence predictions** for automated triage and flag **uncertain cases** for expert radiologist review—prioritizing **clinical safety, ethics, and trust**.

---

## 🎯 Key Objectives

* Detect pneumonia from chest X-ray images using CNNs
* Quantify **prediction confidence** instead of hard decisions
* Optimize classification thresholds to **minimize false negatives**
* Enable **human oversight** in uncertain medical cases

---

## 🧠 Model Architecture

* **Base Model:** ResNet-18 (trained from scratch)
* **Framework:** PyTorch
* **Output:** Binary classification with softmax probabilities
* **Loss Function:** Cross-Entropy Loss
* **Optimizer:** Adam (learning rate = 1e-4)
* **Epochs:** 20

Residual connections help capture subtle lung features such as opacities and consolidations while avoiding vanishing gradients.

---

## 📊 Dataset

**Kaggle Chest X-ray Pneumonia Dataset**

* Total Images: **5,863**
* NORMAL: 1,583 (27%)
* PNEUMONIA: 4,273 (73%)
* Source: Pediatric chest X-rays from Guangzhou Women & Children’s Medical Center

### Data Split

* Train: 70%
* Validation: 15%
* Test: ~15% (624 images)

---

## 🧼 Preprocessing & Augmentation

* Resize to **224 × 224**
* Normalize pixel values to **[-1, 1]**
* **Training augmentations:**

  * Horizontal flip (p = 0.5)
  * Rotation (±10°)
  * Color jitter (brightness/contrast = 0.1)
* Validation & test sets remain unaugmented

### Class Imbalance Handling

* NORMAL class duplicated using `ConcatDataset`
* Prevents bias toward dominant PNEUMONIA class without synthetic data

---

## ⚙️ Methodology

**Pipeline:**

```
X-ray Image
   ↓
Preprocessing & Augmentation
   ↓
ResNet-18 CNN
   ↓
Softmax Probabilities
   ↓
Threshold Optimization
   ↓
Prediction + Confidence Score
```

### Threshold Optimization

* Tested multiple thresholds using validation F1-score
* **Final threshold = 0.99**
* High-confidence predictions (>99%) are auto-classified
* Low-confidence cases flagged for expert review

---

## 📈 Results (Test Set – 624 Images)

| Metric           | Value      |
| ---------------- | ---------- |
| Accuracy         | **87%**    |
| F1-Score         | **0.9001** |
| PNEUMONIA Recall | **96%**    |
| NORMAL Precision | **91%**    |

### Classification Report

| Class     | Precision | Recall | F1   |
| --------- | --------- | ------ | ---- |
| NORMAL    | 0.91      | 0.71   | 0.80 |
| PNEUMONIA | 0.85      | 0.96   | 0.90 |

* Only **16 false negatives**, prioritizing patient safety
* Model saved as `pneumonia_model_final.pth`

---

## 🩺 Human-in-the-Loop Design

* **High-confidence predictions:** Automated triage
* **Uncertain predictions:** Referred to radiologists
* Aligns with ethical AI guidelines for healthcare
* Reduces over-reliance on AI while improving efficiency

---

## 🛠️ Tech Stack

* Python
* PyTorch & Torchvision
* OpenCV
* NumPy
* scikit-learn

---

## ⚠️ Limitations

* Lower recall for NORMAL cases (more false positives)
* Performance may vary across hospitals and demographics
* Does not replace clinical expertise

---

## 🔮 Future Work

* Bayesian uncertainty estimation (MC Dropout)
* Grad-CAM visual explanations
* Multimodal data (vitals + X-rays)
* Federated learning across hospitals
* Web-based deployment for real-time triage

