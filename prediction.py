import pandas as pd
import numpy as np
# Load data
df = pd.read_csv("heart_failure_clinical_records_dataset.csv")
print(df.shape)
print(df.head())
print(df.info())
print(df['DEATH_EVENT'].value_counts())
X = df.drop("DEATH_EVENT", axis=1)
y = df["DEATH_EVENT"]

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.2f}")
best_model = RandomForestClassifier(n_estimators=100, random_state=42)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


# Example patient data (same column order as dataset)
# age, anaemia, creatinine_phosphokinase, diabetes, ejection_fraction,
# high_blood_pressure, platelets, serum_creatinine, serum_sodium, sex,
# smoking, time
new_patient = np.array([[65, 0, 582, 0, 35, 0, 263358.03, 1.1, 130, 1, 0, 4]])

prob = best_model.predict_proba(new_patient)[0][1]
print(f"Predicted Probability of Death: {prob:.2f}")
print(f"Predicted Probability of Survival: {1-prob:.2f}")



