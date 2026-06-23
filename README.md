<div align="center">

# 🍷 Wine Quality Prediction using Random Forest

### Classifying wine quality scores from physicochemical properties

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

</div>

---

## 📌 Overview

This project trains a **Random Forest Classifier** to predict the **quality score of wine**, ranging from 3 to 8, based purely on its **physicochemical properties** such as acidity, sulphates, alcohol content, and density.

No flavor notes, no tasting panel, just raw lab measurements feeding a 200 tree ensemble model that hits **68.12% accuracy** on a genuinely hard multi class problem with imbalanced classes.

---

## ✨ Highlights

| 🎯 What | 📋 Detail |
|---|---|
| **Test Accuracy** | **68.12%** |
| **Dataset Size** | 1,143 wine samples |
| **Features Used** | 11 physicochemical properties |
| **Quality Classes** | 6 (scores 3 through 8) |
| **Model** | Random Forest, 200 trees |
| **Missing Values** | None |

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[📂 Load WineQT.csv] --> B[🎯 Separate target: quality]
    B --> C[✂️ Train test split 80/20]
    C --> D[🌲 Fit Random Forest 200 trees]
    D --> E[🔮 Predict quality on test set]
    E --> F[📊 Evaluate accuracy]
```

---

## 🗂️ Dataset

The dataset (`WineQT.csv`) contains **1,143 wine samples**, each described by **11 physicochemical features** plus an `Id` column and the `quality` target.

* 🧾 **1,143 rows**, **13 columns**
* 🧪 **Features:** fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol
* 🎯 **Target:** `quality`, an integer score from **3 (worst) to 8 (best)**
* ✅ **No missing values** anywhere in the dataset

**Quality score distribution:**

<div align="center">

| Quality Score | Count |
|:---:|:---:|
| 3 | 6 |
| 4 | 33 |
| 5 | 483 |
| 6 | 462 |
| 7 | 143 |
| 8 | 16 |

</div>

⚠️ The dataset is **heavily imbalanced**, with the vast majority of samples falling into quality scores 5 and 6. Scores 3, 4, and 8 are rare, which makes this a genuinely difficult classification problem rather than a clean balanced one.

---

## 🏗️ Model

A **Random Forest Classifier** from scikit learn, tuned with a few key hyperparameters:

```python
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    n_jobs=-1,
    random_state=42
)
```

<div align="center">

| Hyperparameter | Value | Purpose |
|:---:|:---:|---|
| `n_estimators` | 200 | Number of trees in the forest |
| `max_depth` | None | Trees grow until leaves are pure or hit min samples |
| `min_samples_split` | 5 | Minimum samples needed to split a node |
| `min_samples_leaf` | 2 | Minimum samples required at a leaf node |
| `max_features` | sqrt | Number of features considered at each split |
| `n_jobs` | -1 | Uses all available CPU cores |

</div>

---

## ✅ Results

<div align="center">

### 🏆 Test Accuracy: **68.12%**

</div>

For a **6 class, heavily imbalanced** classification problem where most multi class wine quality models hover in a similar range, **68.12% accuracy** is a solid result straight out of the box. The model is trained on an 80/20 split with a fixed random seed for reproducibility.

---

## 🛠️ Tech Stack

<div align="center">

| Category | Tools Used |
|---|---|
| 🐍 Language | Python 3 |
| 🌲 Machine Learning | scikit learn (`RandomForestClassifier`) |
| 📊 Data Handling | Pandas, NumPy |
| 📈 Visualization Ready | Seaborn, Matplotlib (imported, ready for extension) |

</div>

---

## 📁 Project Structure

```
wine-quality-prediction/
│
├── wine_quality_prediction.py   # Main script: load, train, evaluate
├── WineQT.csv                    # Dataset
└── README.md                     # You are here
```

---

## ▶️ Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/sarthakNaikare/wine-quality-prediction.git
   cd wine-quality-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn seaborn matplotlib
   ```

3. **Run the script**
   ```bash
   python wine_quality_prediction.py
   ```

   The console prints the predicted quality scores for the test set followed by the overall accuracy.

---

## 🔮 Future Improvements

* ⚖️ Address class imbalance with techniques like SMOTE or class weighting
* 🎛️ Run `GridSearchCV` or `RandomizedSearchCV` for proper hyperparameter tuning
* 📊 Add a confusion matrix to see exactly which quality scores get confused with each other
* 🌲 Compare against Gradient Boosting or XGBoost for a potential accuracy boost
* 📈 Add feature importance plots to identify which properties matter most for quality

---

<div align="center">

### 👤 Author

**Swapnil Yadav**

⭐ If you found this project useful or interesting, consider giving it a star!

</div>
