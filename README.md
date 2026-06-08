# Real-Time AI Fraud Detection System

An end-to-end Machine Learning pipeline and live web dashboard built to detect fraudulent banking transactions using behavioral anomaly patterns.

## 🚀 Key Project Features
* **SMOTE Balancing:** Resolves the critical 97:3 data imbalance issue so the AI can actually learn fraud characteristics.
* **Random Forest Classifier:** Employs an ensemble of 100 decision trees to evaluate multiple transaction vectors (amount, time, location distance) simultaneously.
* **Model Serialization:** Uses `joblib` to export the trained AI engine so it can run instantly without retraining.
* **Interactive Frontend UI:** Built via Streamlit to allow users or analysts to test transaction payloads instantly.

## 📁 How the System is Structured
* `main.py` — The data engineering, balancing (SMOTE), training, and evaluation pipeline.
* `fraud_detector_model.pkl` — The saved, trained AI binary file.
* `app.py` — The user interface that reads the `.pkl` file to perform live inference.