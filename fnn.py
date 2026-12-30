import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models, callbacks

# Load and clean data
df = pd.read_csv("Mental Health Dataset.csv")
df = df.drop(columns=["Timestamp"], errors="ignore")
df = df.fillna(df.mode().iloc[0])
df = df.drop_duplicates()

# Target and predictors
y = df["Coping_Struggles"].map({"No": 0, "Yes": 1}).values
X = pd.get_dummies(df.drop(columns=["Coping_Struggles"]), dtype=float)

# Split data (80/20 stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Build and train FNN
model = models.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)

model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate
y_prob = model.predict(X_test)
y_pred = (y_prob >= 0.5).astype(int).flatten()

print("FNN Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nFNN Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))

# Save model and feature list
model.save("fnn_model.keras")
joblib.dump(X.columns.tolist(), "feature_columns.joblib")
