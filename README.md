# California Housing Price Prediction 🏡

This project predicts **median house prices** using a **Random Forest Regressor** on the California Housing dataset. It includes a complete **training + inference pipeline**, handling data preprocessing, feature engineering, model training, and prediction generation.

---

## 📌 Features
- Stratified train–test split based on income categories
- Separate pipelines for **numerical** and **categorical** features
- Missing value handling using **median imputation**
- Feature scaling and **one-hot encoding**
- Random Forest regression model
- Model & pipeline persistence using **joblib**

---

## 🧠 Workflow
### Training Phase
- Loads `housing.csv`
- Creates income categories for stratified sampling
- Trains a preprocessing pipeline
- Trains a Random Forest model
- Saves `model.pkl` and `pipeline.pkl`
- Stores test input as `input.csv`

### Inference Phase
- Loads saved model and pipeline
- Transforms input data
- Predicts house prices
- Saves predictions to `output.csv`

---

## 🛠 Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Joblib

---

## 📂 Files
- `housing.csv` – Original dataset
- `model.pkl` – Trained Random Forest model
- `pipeline.pkl` – Preprocessing pipeline
- `input.csv` – Test data for inference
- `output.csv` – Predicted house prices

---

## 🚀 How to Run
```bash
python main.py
