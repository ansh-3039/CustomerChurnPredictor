# 📡 Telecom Customer Churn Predictor

An end-to-end Machine Learning project that predicts telecom customer churn, explains key churn drivers with SHAP, and serves real-time predictions through an interactive Streamlit web application.

---

## 🏗️ System Architecture

![System Architecture](assets/system_architecture.jpg)

---

## 📁 Project Structure

```text
CustomerChurnPredictor/
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv
│   └── processed/
│       ├── X_train.csv
│       ├── y_train.csv
│       ├── X_test.csv
│       └── y_test.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_optimization.ipynb
├── models/
│   ├── churn_model.joblib
│   └── feature_columns.joblib
├── app/
│   └── streamlit_app.py
└── README.md
```

---

## ⚙️ Tech Stack

- **Data & EDA**: Python, Pandas, NumPy, Matplotlib, Seaborn
- **Preprocessing & Balancing**: Scikit-learn (`StandardScaler`, `train_test_split`), Imbalanced-learn (`SMOTEENN`)
- **Modeling & Tuning**: Scikit-learn, XGBoost, Optuna, SHAP
- **App & Deployment**: Streamlit, Joblib, AWS EC2

---

## 🚀 Quick Start

1. **Run the notebooks in order** (`notebooks/01_data_understanding.ipynb` → `05_model_optimization.ipynb`) to generate processed data and train/save the model in `models/`.
2. **Launch the Streamlit app**:
   ```bash
   streamlit run app/streamlit_app.py
   ```
3. **Open in your browser** at `http://localhost:8501`.
