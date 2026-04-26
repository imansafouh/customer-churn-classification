# Telco Customer Churn Prediction

## 📊 Overview
This project builds a complete machine learning pipeline to predict customer churn using a telecom dataset. It covers preprocessing, model training, evaluation, and visualization.

---

## ✅ Pipeline Steps

### 🔹 Data Preprocessing
- Remove duplicates  
- Handle missing values (`TotalCharges` → median)  
- Encode categorical variables (Label Encoding)  
- Convert target (`Churn`) → binary (0/1)  

### 🔹 Outlier Handling
- Z-score method (threshold = 3)  
- Removes extreme values  

### 🔹 Feature Engineering
- Feature Scaling (StandardScaler)  
- Feature Selection (SelectKBest, top 15 features)  

### 🔹 Class Imbalance
- SMOTE applied on training data  

### 🔹 Model
- Random Forest Classifier  
  - `n_estimators = 100`  
  - `max_depth = 10`  

### 🔹 Train/Test Split
- 80% training / 20% testing  
- Stratified split  

---

## 📈 Evaluation

Metrics used:
- Accuracy  
- Precision  
- Recall  
- F1-score  
- ROC-AUC  
- Confusion Matrix  

---

## 📊 Visualizations
- Confusion Matrix  
- ROC Curve  
- Predicted vs Actual  
- Metrics comparison  
- Class distribution  
- Probability distribution  

Saved as:

- `results/churn_results.png`


---

## 🚀 Run

```bash
python main.py
````

---

## 📦 Requirements

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
scipy
```

---

## 🧠 Notes

* Clean modular structure (Preprocessor, Model, Visualizer)
* No data leakage (all transforms after split)
* Suitable for academic and practical use

---

## 🔧 Future Improvements

* Cross-validation
* Hyperparameter tuning
* Feature importance
* Model deployment (API)
