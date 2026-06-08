import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib  # <-- This was missing at the top!

# --- STEP 1 & 2: GENERATE DATA ---
def load_data():
    np.random.seed(42)
    n_samples = 10000
    
    data = {
        'amount': np.random.exponential(scale=100, size=n_samples),
        'dist_from_home': np.random.normal(loc=15, scale=40, size=n_samples),
        'purchase_hour': np.random.randint(0, 24, size=n_samples),
        'is_international': np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1]),
        'is_fraud': np.random.choice([0, 1], size=n_samples, p=[0.97, 0.03]) # 3% Fraud
    }
    
    df = pd.DataFrame(data)
    # Make fraud look suspicious
    df.loc[df['is_fraud'] == 1, 'amount'] = df['amount'] * 5
    df.loc[df['is_fraud'] == 1, 'dist_from_home'] = df['dist_from_home'] * 10
    
    return df

df = load_data()
print("--- Data Preview ---")
print(df.head())

# --- STEP 4: PREPROCESSING & SMOTE ---
print("\n--- Preprocessing & Data Splitting ---")
X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fix class imbalance
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

# --- STEP 5: TRAINING THE MODEL ---
print("\n--- Training the AI Model ---")
ai_model = RandomForestClassifier(n_estimators=100, random_state=42)
ai_model.fit(X_train_balanced, y_train_balanced)
print("Training complete!")

# --- STEP 6: EVALUATION ---
y_pred = ai_model.predict(X_test)
print("\n--- Model Performance Report ---")
print(classification_report(y_test, y_pred))

# --- STEP 7: LIVE TRANSACTION TEST ---
print("\n--- Testing a Single Live Transaction ---")
new_tx = np.array([[4000.0, 800.0, 3, 1]])

prediction = ai_model.predict(new_tx)
probability = ai_model.predict_proba(new_tx)

if prediction[0] == 1:
    print(f"ALERT: This transaction is likely FRAUD! (Confidence: {probability[0][1]*100:.2f}%)")
else:
    print(f"SAFE: Transaction approved. (Confidence: {probability[0][0]*100:.2f}%)")

# --- STEP 8: SAVE THE MODEL ---
print("\n--- Saving the Model ---")
joblib.dump(ai_model, 'fraud_detector_model.pkl')
print("Model saved successfully as 'fraud_detector_model.pkl'!")

# --- VISUALIZATION ---
plt.figure(figsize=(6,5))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Oranges',
            xticklabels=['Predicted Legit', 'Predicted Fraud'],
            yticklabels=['Actual Legit', 'Actual Fraud'])
plt.title('Fraud Model Confusion Matrix')
plt.ylabel('True Category')
plt.xlabel('AI Prediction')
plt.show()
