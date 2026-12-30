import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

# Load and clean data
df = pd.read_csv("Mental Health Dataset.csv")
df = df.drop(columns=["Timestamp"], errors="ignore")
df = df.fillna(df.mode().iloc[0])
df = df.drop_duplicates()

# Target and predictors
y = df["Coping_Struggles"].map({"No": 0, "Yes": 1})
X = pd.get_dummies(df.drop(columns=["Coping_Struggles"]), dtype=float)

# Split data (80/20 stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Train XGBoost
model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss"
)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("XGBoost Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nXGBoost Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))

# Save model and feature list
joblib.dump(model, "xgboost_model.joblib")
joblib.dump(X.columns.tolist(), "feature_columns.joblib")
