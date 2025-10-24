import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.utils import set_random_seed

# Set reproducibility
np.random.seed(42)
set_random_seed(42)

# Load dataset
df = pd.read_csv('/appendix_cancer_prediction_dataset.csv')

# Drop unnecessary columns
if 'Patient_ID' in df.columns:
    df.drop(columns=['Patient_ID'], inplace=True)

#  Encode categorical features
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    if col != 'Appendix_Cancer_Prediction':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# Encode target
target_encoder = LabelEncoder()
df['Appendix_Cancer_Prediction'] = target_encoder.fit_transform(df['Appendix_Cancer_Prediction'])

# Prepare features and target
X = df.drop(columns=['Appendix_Cancer_Prediction'])
y = df['Appendix_Cancer_Prediction']

# Normalize features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# Train Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predictions and evaluation
y_pred = rf.predict(X_test)
y_pred_proba = rf.predict_proba(X_test)[:, 1]

rf_acc = accuracy_score(y_test, y_pred)
rf_f1 = f1_score(y_test, y_pred)
rf_auc = roc_auc_score(y_test, y_pred_proba)

# Display results
print("\n--- Model Evaluation (Random Forest) ---")
print(f"Accuracy: {rf_acc:.2f}")
print(f"F1 Score: {rf_f1:.2f}")
print(f"AUC Score: {rf_auc:.2f}")
