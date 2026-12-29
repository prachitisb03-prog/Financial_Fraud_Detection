import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

# Load training and testing datasets
train_data = pd.read_csv("model_b_train.csv")
test_data = pd.read_csv("model_b_test.csv")

print("Training dataset shape:", train_data.shape)
print("Testing dataset shape:", test_data.shape)

print("\nTraining dataset columns:")
print(train_data.columns.tolist())

print("\nFraud distribution in training data:")
print(train_data["isFraud"].value_counts())
# Select input features
features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "sender_previous_transactions",
    "receiver_previous_transactions",
    "sender_previous_amount",
    "receiver_previous_amount"
]

# Input features
X_train = train_data[features]
X_test = test_data[features]

# Target variable
y_train = train_data["isFraud"]
y_test = test_data["isFraud"]

print("Feature selection completed!")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nTraining fraud cases:", y_train.sum())
print("Testing fraud cases:", y_test.sum())
print("\nStarting Model B training...")

model_b = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model_b.fit(X_train, y_train)

print("\nModel B training completed successfully!")
print("\nEvaluating Model B...")

y_pred = model_b.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))