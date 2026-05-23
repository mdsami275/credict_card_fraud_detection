import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Page Configuration
st.set_page_config(page_title="Fraud Detection Optimizer", layout="wide")
st.title("💳 Credit Card Fraud Detection: Threshold Optimizer")
st.markdown("""
Welcome to the interactive fraud detection dashboard! 
In highly imbalanced datasets, standard accuracy is misleading. Use the slider below to adjust the model's sensitivity (threshold) and see how it impacts the business trade-off between **catching fraud (Recall)** and **preventing false alarms (Precision)**.
""")

# 2. Load the Model and Data (Cached so it only loads once)
@st.cache_resource
def load_assets():
    model = joblib.load('fraud_model.pkl')
    X_test = pd.read_csv('X_test.csv')
    y_test = pd.read_csv('y_test.csv').squeeze() # squeeze converts single-column df to Series
    return model, X_test, y_test

model, X_test, y_test = load_assets()

# Get the raw probabilities for the Fraud class (Class 1)
if 'probs' not in st.session_state:
    st.session_state.probs = model.predict_proba(X_test)[:, 1]

probs = st.session_state.probs

# 3. The Interactive Slider
st.sidebar.header("⚙️ Model Controls")
threshold = st.sidebar.slider(
    "Decision Threshold", 
    min_value=0.01, 
    max_value=0.99, 
    value=0.50, 
    step=0.01,
    help="Lower threshold = Catch more fraud (higher recall), but more false alarms (lower precision)."
)

# 4. Apply the Threshold
y_pred = (probs >= threshold).astype(int)

# 5. Calculate Metrics
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# 6. Display Metrics
st.subheader(f"Current Performance at {threshold:.2f} Threshold")
col1, col2, col3 = st.columns(3)
col1.metric("Recall (Fraud Caught)", f"{recall * 100:.1f}%")
col2.metric("Precision (Accuracy of Flags)", f"{precision * 100:.1f}%")
col3.metric("F1-Score", f"{f1 * 100:.1f}%")

st.divider()

# 7. Display Confusion Matrix
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
            xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'])
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
st.pyplot(fig)