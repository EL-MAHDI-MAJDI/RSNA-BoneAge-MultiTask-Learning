# 🦴 RSNA Bone Age Multi-Task Learning using CNN

A Deep Learning project for **Multi-Task Learning (MTL)** on pediatric hand X-ray images using Convolutional Neural Networks (CNNs).

The model predicts multiple clinical attributes from a single hand radiograph using a shared CNN backbone with task-specific output heads.

---

## Project Overview

This project explores Multi-Task Learning for pediatric bone age assessment.

Given a hand X-ray image, the model simultaneously predicts:

- 👦 **Sex Classification** (Male / Female)
- 🦴 **Bone Age Regression** (Age in months)

Four CNN architectures are evaluated:

- VGG16
- ResNet50
- DenseNet121
- InceptionV3

The objective is to compare their performances and identify the best architecture for bone age prediction.

---

## Dataset

This project uses the **RSNA Pediatric Bone Age Challenge Dataset (N1200)**.

Each sample contains:

- Hand X-ray image
- Sex
- Bone Age (months)

CSV columns:

| Column | Description |
|--------|-------------|
| pid | Image identifier |
| bone_age | Bone age in months |
| female | Sex label (0 = Male, 1 = Female) |

The dataset is not included due to its size.

Download:

- https://www.kaggle.com/datasets/vaillant/rsna-pediatric-bone-age-challenge-n1200

Dataset location:

```text
dataset/
└── RSNA_BoneAge/
    └── images/
```

---

## Project Structure

```text
RSNA-BoneAge-MultiTask-Learning/

├── configs/
├── dataset/
├── notebooks/
├── outputs/
├── scripts/
├── src/
├── app.py
├── README.md
├── requirements.txt
└── LICENSE
```

---

## Workflow

```text
Dataset
   |
   v
Preprocessing
   |
   v
DataLoader
   |
   v
CNN Backbone
   |
   v
Shared Features
   |
   +-------------+
   |             |
 Sex         Bone Age
 Head           Head
```

---

## CNN Architectures

| Model | Input Size |
|------|------------|
| VGG16 | 224×224 |
| ResNet50 | 224×224 |
| DenseNet121 | 224×224 |
| InceptionV3 | 299×299 |

---

## Multi-Task Learning

The model contains:

- Shared CNN feature extractor
- Sex classification head
- Bone age regression head

Loss Function:

```text
Total Loss =
Sex Loss
+
Bone Age Loss
```

Losses:

- Sex Loss → Cross Entropy Loss
- Bone Age Loss → Mean Squared Error (MSE)

---

## Evaluation Metrics

### Classification

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Regression

- MAE
- RMSE
- R² Score

---

## Results

Each architecture is trained and evaluated independently.

The comparison includes:

- Sex classification performance
- Bone age prediction performance

The best-performing model is selected according to the evaluation metrics.

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| 01_Data_Exploration | Dataset analysis |
| 02_Preprocessing | Data preprocessing |
| 03_Model_Architecture | Model design |
| 04_VGG16 | Training & evaluation |
| 05_ResNet50 | Training & evaluation |
| 06_DenseNet121 | Training & evaluation |
| 07_InceptionV3 | Training & evaluation |
| 08_Comparison | Model comparison |

---

## Inference Application

A Gradio application is provided.

Features:

- Upload a hand X-ray image
- Automatic preprocessing
- Prediction using the best trained model
- Display:
  - Predicted Sex
  - Predicted Bone Age

Run:

```bash
python app.py
```

---

## Installation

Clone repository:

```bash
git clone https://github.com/your-username/RSNA-BoneAge-MultiTask-Learning.git

cd RSNA-BoneAge-MultiTask-Learning
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset and place it in:

```text
dataset/RSNA_BoneAge/images/
```

---

## Technologies

- Python
- PyTorch
- TorchVision
- NumPy
- Pandas
- OpenCV
- Scikit-learn
- Matplotlib
- Gradio

---

## Future Improvements

- Vision Transformers (ViT)
- EfficientNet
- ConvNeXt
- Attention Mechanisms
- Hyperparameter Optimization
- Clinical Deployment

---

## Author

**EL MAHDI MAJDI**