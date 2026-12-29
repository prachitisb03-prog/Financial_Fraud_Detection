import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
# Load original datasets
train_data = pd.read_csv("train_data.csv")
test_data = pd.read_csv("test_data.csv")

print("Training dataset shape:", train_data.shape)
print("Testing dataset shape:", test_data.shape)

print("\nDatasets loaded successfully!")
# Select original transaction features
features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

# Prepare input data
X_train = train_data[features]
X_test = test_data[features]

# Prepare target variable
y_train = train_data["isFraud"]
y_test = test_data["isFraud"]

print("Baseline feature selection completed!")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
print("\nStarting Baseline Model training...")

baseline_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

baseline_model.fit(X_train, y_train)

print("\nBaseline Model training completed successfully!")
print("\nEvaluating Baseline Model...")

y_pred = baseline_model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))