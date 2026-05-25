# naive-bayes-breast-cancer-
Gaussian Naive Bayes Classifier on the Breast Cancer dataset — includes dataset exploration with Pandas, 93.71% accuracy, full confusion matrix interpretation (TP/TN/FP/FN), classification report, and single-sample real-time prediction.
# 🧮 Naive Bayes Classifier on Breast Cancer Dataset

A well-structured implementation of the **Gaussian Naive Bayes Classifier** using Python and Scikit-learn. This project applies probabilistic classification to the Breast Cancer Wisconsin dataset, performs detailed dataset exploration, evaluates model performance with multiple metrics, and demonstrates real-time single-sample prediction.

---

## 🔍 Overview

This notebook walks through a complete Naive Bayes classification workflow:

1. **Load & Explore** the Breast Cancer dataset — shape, feature names, class distribution
2. **Inspect** first 5 rows using a Pandas DataFrame for data understanding
3. **Split** data into training and test sets (75/25, stratified)
4. **Train** a Gaussian Naive Bayes model
5. **Predict** and preview the first 10 predictions
6. **Evaluate** with accuracy score, confusion matrix, and full classification report
7. **Interpret** the confusion matrix — TP, TN, FP, FN breakdown
8. **Predict** a real-time label for a single new sample

---

## 📁 Project Structure

```
naive-bayes-breast-cancer/
│
├── naive_Bayes-Implementation.ipynb   # Main Jupyter Notebook
└── README.md                          # Project documentation
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| NumPy | Array operations |
| Pandas | Dataset exploration and DataFrame display |
| Scikit-learn | Dataset, model training & evaluation |
| Jupyter Notebook | Interactive development environment |

---

## 📊 Dataset — Breast Cancer Wisconsin

| Property | Value |
|---|---|
| Total Samples | 569 |
| Features | 30 (cell nucleus measurements) |
| Classes | 2 (Malignant: 212, Benign: 357) |
| Training Samples | 426 |
| Test Samples | 143 |

**Key Features Include:** mean radius, mean texture, mean perimeter, mean area, mean smoothness, worst concavity, worst symmetry, and 22 more.

---

## ⚙️ Model Configuration

```python
GaussianNB()
```

- **Gaussian NB** — assumes each feature follows a normal (Gaussian) distribution per class
- **No hyperparameters required** — Naive Bayes is a probabilistic model that learns class-conditional distributions directly from data
- **`stratify=y`** — preserves the 212/357 malignant/benign ratio in both splits

---

## 📈 Results

| Metric | Value |
|---|---|
| **Accuracy** | **93.71%** |
| Precision (Malignant) | 0.96 |
| Recall (Malignant) | 0.87 |
| F1-Score (Malignant) | 0.91 |
| Precision (Benign) | 0.93 |
| Recall (Benign) | 0.98 |
| F1-Score (Benign) | 0.95 |

### Confusion Matrix

```
              Predicted
              Malignant   Benign
Actual  Malignant  46        7
        Benign      2       88
```

| Term | Value | Meaning |
|---|---|---|
| True Negative (TN) | 46 | Correctly predicted Malignant |
| False Positive (FP) | 7 | Malignant predicted as Benign |
| False Negative (FN) | 2 | Benign predicted as Malignant |
| True Positive (TP) | 88 | Correctly predicted Benign |

> ⚠️ **FN = 2** is critical in medical diagnosis — only 2 benign cases were misclassified as malignant, showing the model is clinically reliable.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/naive-bayes-breast-cancer.git
cd naive-bayes-breast-cancer
```

### 2. Install dependencies

```bash
pip install numpy pandas scikit-learn notebook
```

### 3. Launch the notebook

```bash
jupyter notebook naive_Bayes-Implementation.ipynb
```

---

## 💡 Key Concepts Covered

- What is Naive Bayes and the conditional independence assumption
- Why Gaussian NB suits continuous medical features
- Class distribution analysis before modeling
- Full confusion matrix interpretation (TP, TN, FP, FN)
- Precision vs. Recall tradeoff in medical classification
- Real-time single-sample inference with `predict()`

---

## 🔗 Related Projects

| Project | Algorithm | Dataset |
|---|---|---|
| [SVM](https://github.com/Mubinbilal/svm-breast-cancer) | Kernel-based SVM | Breast Cancer |
| [KNN](https://github.com/Mubinbilal/knn-digits-classifier) | K-Nearest Neighbors | Digits |
| [Random Forest](https://github.com/Mubinbilal/random-forest-iris) | Ensemble | Iris |
| [Decision Tree](https://github.com/Mubinbilal/decision-tree-iris) | Tree-based | Iris |
| [Linear Regression](https://github.com/Mubinbilal/linear-regression-basic) | Regression | Custom |

---

## 🙌 Acknowledgements

Built as part of a hands-on Machine Learning series to explore and compare core supervised learning algorithms using the Scikit-learn library.
